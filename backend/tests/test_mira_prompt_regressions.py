"""What must stay true around the seven corrections of 30 December 2026. The 16 audit cases are in test_mira_prompt_audit.py."""

import asyncio
import json
from datetime import date
from types import SimpleNamespace

import pytest
from google.genai import types

from app.services.mira_gemini import MiraTurn, function_reply
from app.voice.mira_dialogue import ASKS_DETAIL, CHOOSES
from app.voice.mira_phone_identity import MISSED, PHONE_CONFIG
from app.voice.mira_prompt import PHONE_PROMPT
from app.voice.mira_providers import LiveGemini, ProviderUsage, gemini_client
from app.voice.mira_visit import NOTE_CONFIG, note_request, rule_note
from app.voice.mira_wishes import Wish, read_wish
from conftest import make_settings
from test_mira_change_range import vikram
from test_mira_expressive import Socket, Usual
from test_mira_natural_conversation import HALF, KNEE, NINE, ONE, PARKING, TEN, TURNED, TWO, book, pending, played, says, speak, spoken_line, talk, tell
from test_mira_phone import phone  # noqa: F401
from test_mira_prompt_audit import NOTE, connected, expressive, field, intercept, no_network, reply, spoken_inputs  # noqa: F401

TODAY, TOMORROW = date(2026, 12, 24), date(2026, 12, 25)
ASK_WHEN = tell("Sorry to hear that. When would you like to come in?")
THREE = tell("Dr Meera Kulkarni is free tomorrow at 9:00 AM, 9:30 AM and 10:00 AM. Which is better?", NINE, HALF, TEN)


def sent(call):
    return call.engine.generate.await_args.args[0][-1].parts[0].text


def dynamic(config):
    return config.system_instruction.removeprefix(PHONE_PROMPT)


def move(slot, visit=32):
    return "prepare_rescheduling", {"appointment_id": visit, "slot_id": slot}


# ------------------------------------------------------------ Times of the past, and times for a visit

@pytest.mark.parametrize("words, kept", [
    ("My knee started hurting at 12:30 AM.", "12:30 AM"), ("My knee pain is bad, I took my medicine at 12 AM.", "12 AM"),
    ("My knee is hurting. It started at 12:05 a.m.", "12:05 a.m"), ("My knee pain started at 12:30 PM.", "12:30 PM"),
    ("my knee was hurting at 12:30 am", "12:30 am"), ("My knee pain, I had taken a tablet at 12.30 AM", "12.30 AM")])
def test_a_time_of_the_past_stays_as_said_and_is_no_wish(phone, words, kept):  # noqa: F811
    call = talk(phone, ASK_WHEN)
    says(call, words)
    engine = call.engine
    note = note_request(engine.visit_words)[0].parts[0].text
    assert kept in sent(call) and kept in engine.visit_words[-1][0] and kept in note
    assert not engine.wish.names_time and not engine.asked.names_time and "AM means" not in dynamic(engine.generate.await_args.args[1])


@pytest.mark.parametrize("words, wish", [
    ("My knee started hurting at 12:30 AM. Tomorrow after 11 AM is fine.", {"after": 660}),
    ("My knee started hurting at 12:30 AM. Can I come tomorrow after 11 AM?", {"after": 660}),
    ("I took my medicine at 12 AM, can I come tomorrow at 10 AM", {"times": (600,)}),
    ("I took the tablet at 12 AM and 6 AM. Tomorrow at 10 AM please", {"times": (600,)}),
    ("My knee was hurting at 2 AM. Tomorrow, no sorry, 12 PM", {"times": (720,)}),
    ("I will come tomorrow after 12:30AM", {"after": 750}), ("I want to come tomorrow at 12:30 AM.", {"times": (750,)}),
    ("tomorrow at 12 noon", {"times": (720,)}), ("tomorrow between 10 AM and 12:30 PM", {"after": 600, "before": 750})])
def test_only_the_time_for_the_visit_is_a_wish(phone, words, wish):  # noqa: F811
    call = talk(phone, ASK_WHEN)
    says(call, words)
    asked = call.engine.asked
    assert (asked.times, asked.after, asked.before) == (wish.get("times", ()), wish.get("after"), wish.get("before"))
    assert asked.days == {TOMORROW}


def test_leave_from_work_is_still_a_time_they_can_come():
    assert read_wish("I have taken leave tomorrow, at 10 AM", TODAY).times == (600,)
    assert read_wish("My knee is paining tomorrow at 10 AM", TODAY).times == (600,)


def test_midnight_is_noon_only_until_they_say_midnight():
    assert read_wish("tomorrow at 12:30 AM", TODAY).times == (750,)
    assert read_wish("tomorrow at 12:30 AM, not midnight", TODAY).times == (750,)
    assert read_wish("tomorrow at 12 AM midnight", TODAY).times == (0,)


def test_a_midnight_visit_is_explained_and_not_rewritten(phone):  # noqa: F811
    call = talk(phone, tell("Dr Vikram Balan is free tomorrow at 12:30 PM. Would that work?", "D05-20261225-1230"), book("D05-20261225-1230"))
    answer = says(call, "My knee is paining, I want to come tomorrow at 12:30 AM.")[0]
    assert "12:30 AM" in sent(call) and "12:30 AM means 12:30 PM" in dynamic(call.engine.generate.await_args.args[1])
    assert "12:30 PM" in answer
    says(call, "Yes, 12:30 AM is fine")
    assert pending(call) == "D05-20261225-1230" and not call.booked()
    says(call, "Yes, 12:30 AM works")
    assert call.booked() == ["D05-20261225-1230"]


def test_the_draft_note_keeps_both_times():
    turns = [("My knee started hurting at 12:30 AM. Tomorrow after 11 AM is fine.", False)]
    assert "12:30 AM" in rule_note(turns)["description"] and "PM" not in rule_note(turns)["description"]


# ------------------------------------------------------------ Asking about a time, and choosing it

@pytest.mark.parametrize("words", [
    "could you repeat the second slot", "can you tell me the second time", "okay what was the second time", "ok, which one was the second", "Haan, can you repeat the second one",
    "Yes, what is the second time", "Sorry, what was the second one", "Say the second time again", "I didn't hear the second one", "sorry I did not catch the second slot",
    "I want to know the second time", "Please tell me the second slot", "Can you please repeat the second option", "Yeah, may I know the second time"])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_asking_about_a_time_never_prepares_it(phone, words, model):  # noqa: F811
    call = talk(phone, TWO, book(model), book(NINE))
    assert says(call, KNEE, words)[1] == "That's 9:30 AM."
    assert pending(call) is None and not call.booked() and [slot["id"] for slot in call.engine.offer.slots] == [NINE, HALF]
    says(call, "The first one")
    assert pending(call) == NINE and not call.booked()


def test_that_one_after_a_repeated_time_is_that_time(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF), book(NINE))
    says(call, KNEE, "Okay, what was the second time?", "Okay, that one")
    assert pending(call) == HALF


@pytest.mark.parametrize("offer, words, meant", [
    (TWO, "The second one please.", HALF), (TWO, "I'll take the first one.", NINE), (TWO, "The later one.", HALF), (TWO, "Can you book the second one?", HALF),
    (TWO, "Could you please book the first slot", NINE), (TURNED, "The first one.", HALF), (TURNED, "The later one.", HALF), (THREE, "the third one", TEN),
    (TWO, "What about the second one, that works for me", HALF)])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_a_real_choice_is_still_a_choice(phone, offer, words, meant, model):  # noqa: F811
    call = talk(phone, offer, book(model))
    says(call, KNEE, words)
    assert pending(call) == meant and not call.booked()


@pytest.mark.parametrize("model", [NINE, HALF])
def test_not_the_first_one_never_chooses_the_first(phone, model):  # noqa: F811
    call = talk(phone, TWO, book(model))
    says(call, KNEE, "Not the first one.")
    assert pending(call) != NINE and not call.booked()


def test_three_times_and_a_plain_request_to_repeat(phone):  # noqa: F811
    call = talk(phone, THREE, book(TEN))
    answer = says(call, KNEE, "Can you tell me the times again")[1]
    assert all(time in answer for time in ("9:00 AM", "9:30 AM", "10:00 AM")) and pending(call) is None


def test_two_doctors_at_one_time_are_told_apart(phone):  # noqa: F811
    vikram_slot, meera_slot = "D05-20261225-1100", "D06-20261225-1100"
    call = talk(phone, tell("Dr Vikram Balan is free tomorrow at 11:00 AM, and Dr Meera Kulkarni is free tomorrow at 11:00 AM. Who would you like to see?",
                            vikram_slot, meera_slot), book(vikram_slot))
    answer = says(call, "I have knee pain since two days, tomorrow at 11 AM", "Sorry, what was the second one")[1]
    assert pending(call) is None and "Meera" in answer and "Vikram" not in answer


def test_a_question_about_another_day_or_doctor_is_not_an_old_time(phone):  # noqa: F811
    for words in ("What is the first slot on Monday", "What is the first time with Dr Vikram Balan"):
        call = talk(phone, TWO, PARKING)
        says(call, KNEE, words)
        call.engine.planning, call.engine.planned_text = True, words
        call.engine._hear_wish(words)
        assert not call.engine._asked_about_offer("what is the first slot")


def test_a_question_for_someone_else_uses_no_old_offer(phone):  # noqa: F811
    call = talk(phone, TWO)
    says(call, KNEE)
    engine = call.engine
    engine.planning, engine.for_someone_else = True, True
    assert not engine._asked_about_offer("what was the second time") and not engine._choosing_now()


def test_a_time_that_is_gone_is_not_prepared(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF), book(HALF), PARKING)
    says(call, KNEE, "What was the second time?")
    call.docs.add("appointments", {"id": 900, "patient_id": "P9", "slot_id": HALF, "status": "confirmed", "version": 1})
    says(call, "The second one please")
    assert pending(call) != HALF and call.booked() == [HALF]


def test_words_that_only_look_alike():
    for words in ("can you book the second one", "the second one please", "yes that one", "can you make it earlier", "i can't get the second one", "it is a repeat visit so the second one"):
        assert not ASKS_DETAIL.search(words)
    for words in ("can you tell me if the second one is fine", "i want to know the second time"):
        assert ASKS_DETAIL.search(words) and not CHOOSES.search(words)


# ------------------------------------------------------------ Moving a visit

def moving(phone, *plans):  # noqa: F811
    call = vikram(phone, *plans)
    engine = call.engine
    engine.quick = engine.ask_reason = engine.ask_when = True
    says(call, "What time is my appointment?", "Vikram Kumar.", "I want to reschedule it to 30 December, between 10 AM and 11 AM")
    assert engine.offer.operation == "reschedule"
    return call


def test_asking_about_a_time_never_moves_the_visit(phone):  # noqa: F811
    second = "D06-20261230-1030"
    call = moving(phone, move(second), PARKING, move(second))
    assert says(call, "Okay, what was the second time?")[0] == "That's 10:30 AM."
    assert pending(call) is None
    says(call, "Do you have parking?", "The second one please")
    waiting = call.engine.snapshot()["pending"]
    assert waiting["operation"] == "reschedule" and waiting["slot"]["id"] == second
    assert sorted(call.booked()) == ["D05-20261224-0900", "D06-20261230-0900"]
    says(call, "Yes")
    assert sorted(call.booked()) == ["D05-20261224-0900", second]


def test_each_request_names_its_own_tool(phone):  # noqa: F811
    call = talk(phone, TWO, PARKING)
    says(call, KNEE)
    call.engine.wish = Wish()  # The next turn names no time.
    assert "call prepare_booking" in dynamic(call.engine.turn_config()) and "call prepare_rescheduling" not in dynamic(call.engine.turn_config())
    call = moving(phone)
    before = call.engine.offer
    text = dynamic(call.engine.turn_config())
    assert "call prepare_rescheduling" in text and "call prepare_booking" not in text and call.engine.offer is before


def test_cancelling_does_not_ask_for_a_booking(phone):  # noqa: F811
    call = vikram(phone, ("get_patient_appointments", {"purpose": "cancel"}), PARKING)
    says(call, "I want to cancel my appointment", "Vikram Kumar.")
    text = dynamic(call.engine.turn_config())
    assert "call prepare_booking" not in text and call.engine.snapshot()["pending"]["operation"] == "cancel"


@pytest.mark.parametrize("delivery, told", [("completed", True), ("queued", False), ("interrupted", False), ("unknown", False)])
def test_only_times_that_were_heard_can_be_chosen(phone, delivery, told):  # noqa: F811
    from dataclasses import replace
    call = talk(phone, TWO)
    says(call, KNEE)
    call.engine.wish = Wish()
    call.engine.offer = replace(call.engine.offer, playback_id=4, delivery=delivery)
    assert ("You just offered" in dynamic(call.engine.turn_config())) is told
    assert call.engine.offer.delivery == delivery
    call.engine.played(3)  # A late message about older speech.
    assert call.engine.offer.delivery == delivery


# ------------------------------------------------------------ An answer that can't be used

THOUGHT = {"content": {"role": "model", "parts": [{"text": "They want a doctor.", "thought": True}]}, "finishReason": "STOP"}
GOOD = reply("How long has it been hurting?")
BAD = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}]}


@pytest.mark.parametrize("answer", [
    BAD, {"candidates": []}, {}, {"candidates": [{"content": {}, "finishReason": "STOP"}]}, {"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "STOP"}]},
    {"candidates": [THOUGHT]}, {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello there"}]}, "finishReason": "STOP"}]},
    {"candidates": [GOOD["candidates"][0] | {"finishReason": "MAX_TOKENS"}]}, {"promptFeedback": {"blockReason": "SAFETY"}},
    {"candidates": [{"finishReason": "SAFETY"}]}, reply("[softly] [gently]"), reply("   ")])
def test_an_unusable_answer_asks_once_more_and_then_hands_over(phone, answer):  # noqa: F811
    call = talk(phone, known=None)
    bodies = connected(call.engine, answer)
    history = list(call.engine.state.history)
    first, _ = says(call, "My back is hurting.", "My back is hurting a lot.")
    assert first == MISSED and [row[2] for row in call.log] == ["model_retry", "provider_recovery"]
    assert len(bodies) == 2 and call.engine.state.history == history and pending(call) is None and not call.booked()
    assert not any(word in str(call.log) for word in ("SAFETY", "MALFORMED", "softly", "Hello there", "They want"))


def test_a_good_answer_starts_the_count_again(phone):  # noqa: F811
    call = talk(phone, known=None)
    bodies = connected(call.engine, BAD, GOOD, BAD)
    says(call, "My back is hurting.", "My back is hurting a lot.", "It is really bad.")
    assert [row[2] for row in call.log] == ["model_retry", "reply", "model_retry"] and len(bodies) == 3


def chunked(*chunks):
    """An SDK whose one answer arrives in these pieces."""
    settings = make_settings(gemini_api_key="offline-key", gemini_model="gemini-3.5-flash")
    client, usage = gemini_client(settings), ProviderUsage()

    async def send(*_args, **_options):
        async def stream():
            for chunk in chunks:
                yield SimpleNamespace(body=json.dumps(chunk), headers={})
        return stream()

    client.models._api_client.async_request_streamed = send
    return LiveGemini(settings, usage, client.models), usage


COUNTS = {"usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 40}}


def test_the_last_chunk_with_only_usage_hides_nothing(phone):  # noqa: F811
    call = talk(phone, known=None)
    call.engine.generate, usage = chunked(GOOD, COUNTS)
    assert says(call, "My back is hurting.") == ["I'm sorry to hear that. How long has it been hurting?"]
    assert usage.prompt_tokens == 900 and usage.output_tokens == 40 and usage.unmetered_requests == 0
    assert {"gemini_first_part_ms", "gemini_function_complete_ms"} <= call.engine.generate.timings.keys()
    generate, _ = chunked(BAD, COUNTS, {"candidates": [{"finishReason": "STOP"}]})
    answer = asyncio.run(generate([types.Content(role="user", parts=[types.Part(text="Hi")])], PHONE_CONFIG))
    assert answer.candidates[0].finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL and not call.engine.usable(answer)


def test_a_bad_answer_does_not_throw_away_a_good_one_on_its_way(phone):  # noqa: F811
    call = talk(phone, known=None)
    call.engine.plan_timeouts, asked = (.02, 1), []

    async def generate(*_):
        asked.append(1)
        if len(asked) == 1:
            await asyncio.sleep(.08)
            return function_reply(tell("How long has it been hurting?"))
        return types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="MALFORMED_FUNCTION_CALL")])

    call.engine.generate = generate
    assert says(call, "My back is hurting.") == ["I'm sorry to hear that. How long has it been hurting?"] and len(asked) == 2


@pytest.mark.parametrize("plan", [("prepare_booking", {"slot_id": 7, "extra": True}), ("confirm_booking", {"slot_id": HALF}), ("delete_everything", {}),
                                  book("D99-20261225-0900"), book("D06-20261225-0330"), move(HALF, 777)])
def test_tools_and_facts_are_still_checked(phone, plan):  # noqa: F811
    call = talk(phone, plan)
    says(call, KNEE)
    assert pending(call) is None and not call.booked() and call.log[-1][2] not in {"model_retry", "provider_recovery"}


def test_a_visit_note_needs_no_tool(phone):  # noqa: F811
    note = {"candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(NOTE)}]}, "finishReason": "STOP"}]}
    holder = SimpleNamespace()
    connected(holder, note)
    answer = asyncio.run(holder.generate(note_request([("My back is hurting.", False)]), NOTE_CONFIG))
    assert json.loads(answer.candidates[0].content.parts[0].text) == NOTE


@pytest.mark.parametrize("model, level, wire", [
    ("gemini-3.5-flash", None, "MINIMAL"), ("gemini-3.5-flash", "low", "LOW"), ("gemini-3.8-flash", None, "LOW"), ("gemini-3.8-flash", "medium", "MEDIUM"),
    ("gemini-3.8-flash", "high", "HIGH"), ("gemini-3.8-flash", "provider_default", None), ("gemini-9-flash", None, "MINIMAL"), ("gemini-9-flash", "low", "LOW"),
    ("gemini-9-flash", "provider_default", None)])
@pytest.mark.parametrize("config", [PHONE_CONFIG, NOTE_CONFIG], ids=["phone", "note"])
def test_the_configured_thinking_is_what_is_sent(model, level, wire, config):
    before, holder = config.model_dump_json(), SimpleNamespace()
    bodies = connected(holder, GOOD, gemini_model=model, gemini_thinking_level=level)
    asyncio.run(holder.generate([types.Content(role="user", parts=[types.Part(text="Hi")])], config))
    thinking = field(field(bodies[0], "generationConfig", "generation_config"), "thinkingConfig", "thinking_config")
    assert (thinking and str(getattr(level := field(thinking, "thinkingLevel", "thinking_level"), "value", level))) == wire
    assert config.model_dump_json() == before


def test_two_calls_at_once_keep_their_own_thinking():
    async def both():
        holders = [SimpleNamespace(), SimpleNamespace()]
        bodies = [connected(holder, GOOD, gemini_model="gemini-3.8-flash", gemini_thinking_level=level) for holder, level in zip(holders, ("low", "high"))]
        said = [types.Content(role="user", parts=[types.Part(text="Hi")])]
        await asyncio.gather(*(holder.generate(said, PHONE_CONFIG) for holder in holders for _ in range(5)))
        return [{str(field(body["generationConfig"]["thinkingConfig"], "thinkingLevel", "thinking_level")).split(".")[-1] for body in sent} for sent in bodies]

    assert asyncio.run(both()) == [{"LOW"}, {"HIGH"}]


# ------------------------------------------------------------ The feeling, and the words

def feels(text, feeling):
    return "reply", {"text": text, "feeling": feeling, "offered_slot_ids": []}


@pytest.mark.parametrize("raw, feeling, words, felt", [
    ("[softly] How long has it been hurting?", "gentle concern", "How long has it been hurting?", "gentle concern"),
    ("{concerned} When did it start?", "", "When did it start?", "concerned"), ("When did it start?", "warm", "When did it start?", "warm"),
    ("When did it start?", "", "When did it start?", ""), ("When did it start?", "Dr Rao is free at 10", "When did it start?", "")])
def test_words_and_feeling_stay_apart(phone, raw, feeling, words, felt):  # noqa: F811
    call = talk(phone, feels(raw, feeling), known=None)
    spoken = f"I'm sorry to hear that. {words}"
    assert says(call, "My knee is paining a lot.") == [spoken] and call.engine.feeling == felt
    heard = [part.function_response.response for turn in call.engine.state.history for message in turn for part in message.parts if part.function_response]
    assert heard[-1]["spoken"] == spoken


def test_a_note_beside_another_tool_is_not_spoken(phone):  # noqa: F811
    call = talk(phone)
    call.engine.generate.side_effect = [function_reply(("find_appointments", {"department_id": "orthopaedics", "date": "2026-12-25"}), feels("[softly]", "sad"))]
    answer = says(call, "I have knee pain since two days, any time tomorrow")[0]
    assert "softly" not in answer and MISSED not in answer and "Dr" in answer and call.engine.feeling == ""


class Plain(Usual):
    async def stream(self, text):
        self.said.append(text)
        yield b"\x70\x17" * 1600


class Broken(Socket):
    def __init__(self):
        super().__init__(broken=True)


def performed(phone, work, *plans, failing=False):  # noqa: F811
    async def call():
        sockets, line = [], spoken_line(phone, *plans)
        async with expressive(line, sockets) as speech:
            if failing:
                async def broken(url, **_options):
                    sockets.append(Broken())
                    return sockets[-1]
                speech.connector, speech.usual = broken, Plain()
            line.voice.tts = speech
            await work(line)
            await line.voice.stop()
            return spoken_inputs(sockets), speech.usual.said, line

    return asyncio.run(call())


JOKE, COLD = feels("Sounds like a busy office. How long have you had it?", "amused"), "This cold is so bad my whole office is avoiding me."
SAD = feels("Three days sounds hard. When would you like to come in?", "gentle concern")


def test_each_reply_has_its_own_feeling_and_a_wait_has_none(phone):  # noqa: F811
    async def work(line):
        engine = line.talk.engine
        await speak(line, COLD)
        await played(line)
        line.voice.input = None
        before = (engine.last_reply, engine.question, engine.offer, engine.snapshot()["pending"], list(engine.state.history))
        await line.voice._one_moment()
        await line.voice.stream_task
        assert before == (engine.last_reply, engine.question, engine.offer, engine.snapshot()["pending"], engine.state.history)
        line.voice.moment_over.set()
        await speak(line, "For three days, and I feel so weak.")
        await played(line)

    inputs, _, _ = performed(phone, work, JOKE, SAD)
    assert [text.split("] ")[0] for text in inputs] == ["[Indian accent, normal phone call, amused", "[Indian accent, normal phone call", "[Indian accent, normal phone call, gentle concern"]


@pytest.mark.parametrize("intent", ["phone_emergency", "emergency_check", "model_retry", "provider_recovery", "silence", "database_busy", "phone_goodbye", "readback",
                                    "confirmation", "transfer_to_receptionist", "recording_stopped"])
def test_the_applications_own_messages_have_no_feeling(phone, intent):  # noqa: F811
    async def work(line):
        await speak(line, COLD)
        await line.voice.stream_task
        await line.voice.speech_start()  # They interrupt it.
        line.voice.input = None
        await line.voice._speak(MiraTurn("This is what the application says.", intent), 0.0)
        await line.voice.stream_task

    inputs, _, _ = performed(phone, work, JOKE)
    assert len(inputs) == 2 and "amused" in inputs[0] and inputs[1].startswith("[Indian accent, normal phone call] ")


def test_an_emergency_and_a_readback_after_a_joke(phone):  # noqa: F811
    for words in ("My father has chest pain and cannot breathe", "Yes"):
        async def work(line):
            engine = line.talk.engine
            await speak(line, COLD)
            await played(line)
            line.voice.input = None
            if words == "Yes":
                await speak(line, KNEE)
                await played(line)
                line.voice.input = None
            await speak(line, words)
            await line.voice.stream_task
            assert words != "Yes" or engine.snapshot()["pending"]

        inputs, _, _ = performed(phone, work, JOKE, ONE)
        assert "amused" in inputs[0] and "amused" not in inputs[-1] and inputs[-1].startswith("[Indian accent, normal phone call] ")


def test_the_usual_voice_gets_clean_words(phone):  # noqa: F811
    async def work(line):
        await speak(line, COLD)
        await line.voice.stream_task

    _, said, line = performed(phone, work, feels("[laughs] Sounds like a busy office. How long have you had it?", "amused"), failing=True)
    assert said == ["Sounds like a busy office. How long have you had it?"] and "laughs" not in line.voice.last_turn.reply


# ------------------------------------------------------------ Safety

def test_nothing_is_saved_without_a_yes_to_a_question_they_heard(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF), book(HALF), PARKING)
    says(call, KNEE, "Could you repeat the second slot?")
    asyncio.run(call.say("Yes", heard=False))
    assert pending(call) == HALF and not call.booked()
    asyncio.run(call.say("Yes"))  # They did not hear the question, so it is asked again.
    assert pending(call) == HALF and not call.booked()
    says(call, "Yes")
    assert call.booked() == [HALF]
    says(call, "Yes")
    assert call.booked() == [HALF]


# ------------------------------------------------------------ The call of 30 December 2026, 14:20: a question about the doctor on offer

LATEST = "D11-20261225-1330"
NISHA = tell("Dr Nisha Krishnan is our doctor in General Medicine for these symptoms. Shall I book tomorrow at 1:30 PM for you?", LATEST)


def nisha_on_offer(phone, *plans):  # noqa: F811
    call = talk(phone, tell("How long have you been having these symptoms?"),
                tell("For fever and headache, I can book you with Dr Dev Malhotra in General Medicine. When would you like to come?"),
                tell("Dr Dev Malhotra is not free after 6:00 PM. Would you like me to look for another doctor?"), *plans)
    says(call, "I have fever, headache and vomiting", "No", "Around three to four days.", "I would like to come after 06:00.")
    assert [slot["id"] for slot in call.engine.state.slots] == [LATEST]
    return call


@pytest.mark.parametrize("words", [
    "So before that, I want to know Nisha Krishnan is good about this treatment.", "Dr Nisha Krishnan is good for this treatment or not", "Is Dr Nisha good for this?",
    "Tell me about Dr Nisha Krishnan", "But Nisha Krishnan, she treats fever"])
def test_a_question_about_the_doctor_is_answered_and_the_time_stays(phone, words):  # noqa: F811
    call = nisha_on_offer(phone, NISHA, book(LATEST))
    answer = says(call, words)[0]
    assert "our doctor in General Medicine for these symptoms" in answer and "11:00 AM" not in answer
    assert [slot["id"] for slot in call.engine.state.slots] == [LATEST] and pending(call) is None and not call.booked()
    says(call, "Yes, that is fine")
    assert pending(call) == LATEST and not call.booked()
    says(call, "Yes")
    assert call.booked() == [LATEST]


def test_an_answer_without_a_time_also_keeps_the_offer(phone):  # noqa: F811
    call = nisha_on_offer(phone, tell("I can't say who is better, but Dr Nisha Krishnan sees fever and headache in General Medicine."), book(LATEST))
    answer = says(call, "I want to know if Dr Nisha Krishnan is good")[0]
    assert "sees fever" in answer and "11:00 AM" not in answer
    says(call, "Okay, book it")
    assert pending(call) == LATEST


def test_praise_that_nobody_can_check_is_still_not_said(phone):  # noqa: F811
    call = nisha_on_offer(phone, tell("Yes, she is the best doctor and very experienced. Shall I book tomorrow at 1:30 PM for you?", LATEST))
    answer = says(call, "I want to know if Dr Nisha Krishnan is good")[0]
    assert "best" not in answer and "experienced" not in answer and not call.booked()


def test_choosing_another_doctor_still_brings_that_doctors_times(phone):  # noqa: F811
    call = nisha_on_offer(phone, NISHA)
    answer = says(call, "I prefer Dr Dev Malhotra")[0]
    assert "Dr Dev Malhotra" in answer and "9:00 AM" in answer and {slot["doctor_id"] for slot in call.engine.state.slots} == {"D12"}
