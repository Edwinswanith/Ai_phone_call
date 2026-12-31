"""Every sentence a telephone caller speaks must reach the model, in the caller's own words."""

import asyncio
from dataclasses import replace
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from app.api.mira_phone import PhoneMedia, PhoneVoice
from app.services.mira_gemini import function_reply
from app.services.mira_phone_store import CallRepository
from app.voice.mira_phone_identity import PHONE_CONFIG, PhoneGemini, agrees, time_ranges
from app.voice.mira_voice import VoiceEvent
from test_mira_attribution import QUIET, VOICE, OfflineNova, ReplayVad, packet
from test_mira_phone import CALL_ID, CALLER, phone  # noqa: F401
from test_mira_returning_caller import HALF_PAST, TEN, patient

# The words that recognition returned on the call of 2026-12-23 17:30, each with one doubtful word.
CALL = [("I would like to book an appointment", "book"),
        ("I have a heavy fever, so I want to book a appointment. So could you help me with that?", "fever"),
        ("So could you help me ask that?", "ask"),
        ("heavy fever. So can you suggest me any doctor for the free slot?", "suggest")]
ASK_DOCTOR = ("ask_clarification", {"subject": "doctor"})
FIND = ("find_appointments", {"department_id": "general-medicine", "caller_is_unwell": True})


class Caller:
    def __init__(self, repo, docs, *plans):
        docs.rows_by_name.setdefault("departments", [{"id": "general-medicine", "name": "General Medicine"}])
        docs.rows_by_name.setdefault("specializations", [{"id": 1, "name": "Internal Medicine"}])
        docs.rows_by_name["doctors"][0].update(department_id="general-medicine", specialization_id=1)
        call, _ = repo.reserve(CALL_ID, CALLER, 180)
        self.engine, self.events = PhoneGemini(repo, call), []
        self.engine.generate = AsyncMock(side_effect=[function_reply(plan) for plan in plans])
        self.engine.generate.timings = {}

        async def emit(event):
            self.events.append(event)

        self.voice = PhoneVoice(self.engine, emit, stt=OfflineNova(), settle=.01, final_wait=.05,
                                pre_turn=self.engine.identity_turn)

    async def hear(self):
        """Let Mira's current reply finish."""
        for marker in ("playback_started", "playback_voiced", "playback_finished"):
            await self.voice.event(VoiceEvent(event=marker, playback_id=self.voice.playback_id, audio_kind="local_voice"))

    async def say(self, text, low_word=None, *, audio_from=8, words_from=.16, wait=True):
        first = self.voice.timeline.cursor / 8000
        self.voice.vad = ReplayVad()
        for index in range(1, 238):
            await self.voice.audio(VOICE if audio_from < index <= 208 else QUIET)
        if text:
            result = packet(text, onset=first + words_from, end=first + 4.16, coverage=first + 4.74, low_word=low_word)
            await self.voice.from_provider(result)
        if wait:
            await asyncio.wait_for(self.voice.pending_task, 2)

    def sent(self):
        return [call.args[0][-1].parts[0].text for call in self.engine.generate.await_args_list]

    def replies(self):
        return [event["text"] for event in self.events if event["event"] == "speak"]

    def trace(self):
        return [event for event in self.events if event["event"] == "turn_trace"]


def run(repo, docs, scenario, *plans):
    async def body():
        caller = Caller(repo, docs, *plans)
        await caller.voice.start()
        await caller.hear()
        try:
            await scenario(caller)
        finally:
            await caller.voice.stop()
        return caller

    return asyncio.run(body())


def test_the_failed_call_now_reaches_the_model_word_for_word(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs, "Rita Thomas", "P9", TEN)

    async def scenario(caller):
        for text, low_word in CALL:
            await caller.say(text, low_word)
            await caller.hear()

    caller = run(repo, docs, scenario, ASK_DOCTOR, FIND, FIND, FIND)
    assert caller.sent() == [text for text, _ in CALL]
    assert [(turn["heard"], turn["sent_to_model"]) for turn in caller.trace()] == [(text, text) for text, _ in CALL]
    assert caller.trace()[1]["audio_note"] and caller.trace()[1]["tools"] == ["find_appointments"]
    history = str(caller.engine.generate.await_args.args[0])
    assert all(text in history for text, _ in CALL)
    replies = caller.replies()[1:]
    assert "see a doctor about" in replies[0]
    assert replies[1].startswith("I'm sorry you're feeling unwell. In General Medicine, I can offer Dr Asha Demo")
    assert "10:30 AM" in replies[1] and "10:00 AM" not in replies[1]  # Another patient has ten o'clock.
    assert not any("wasn't sure what I heard" in reply for reply in replies)


def test_a_doubtful_caller_books_and_only_a_clear_yes_saves(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("I'm having a heavy fever", "heavy")
        await caller.hear()
        await caller.say("The second one please", "second")
        assert "your name" in caller.replies()[-1]
        await caller.hear()
        await caller.say("Anita Rao", "rao")
        assert caller.replies()[-1].endswith("for Anita Rao. Shall I book it?")
        await caller.hear()
        await caller.say("Hmm")  # Not a "yes".
        assert not docs.rows_by_name["appointments"]
        await caller.hear()
        await asyncio.sleep(.35)  # Mira ignores a "yes" that starts before a person could have heard the question.
        await caller.say("Yes")
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    caller = run(repo, docs, scenario, FIND, ("prepare_booking", {"slot_id": HALF_PAST}))
    assert caller.sent() == ["I'm having a heavy fever", "The second one please"]
    assert docs.rows_by_name["appointments"][0]["slot_id"] == HALF_PAST


def test_the_start_of_a_sentence_is_kept_when_speech_is_noticed_late(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("I have a heavy fever today", audio_from=60, words_from=.3)

    assert run(repo, docs, scenario, FIND).sent() == ["I have a heavy fever today"]


def test_speaking_again_while_mira_thinks_keeps_the_first_part(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        plan, waiting = caller.engine.generate.side_effect, asyncio.Event()

        async def slow(*_):
            if not waiting.is_set():
                waiting.set()
                await asyncio.sleep(30)
            return next(plan)

        caller.engine.generate.side_effect = slow
        await caller.say("I have a heavy fever", wait=False)
        await asyncio.wait_for(waiting.wait(), 2)
        await caller.say("and I want to see a doctor")

    caller = run(repo, docs, scenario, FIND)
    assert caller.sent()[-1] == "I have a heavy fever and I want to see a doctor"
    assert len(caller.replies()) == 2


def test_noise_repeats_the_same_question_and_then_stays_quiet(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("I would like to book an appointment")
        await caller.say("")  # Over Mira's reply.
        await caller.hear()
        await caller.say("")  # After Mira's reply.
        await caller.hear()
        await caller.say("")

    replies = run(repo, docs, scenario, ASK_DOCTOR).replies()[1:]
    assert replies[1] == replies[0] and replies[2] == "Sorry, I didn't catch that. " + replies[0] and len(replies) == 3


@pytest.mark.parametrize("text", ["I'm having a heavy fever", "I am diabetic, so I need a doctor", "This is about my knee",
                                  "I need treatment for my knee pain"])
def test_symptoms_are_not_names_or_reasons_to_hang_up(phone, text):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say(text)
        assert caller.engine.name is None

    assert run(repo, docs, scenario, FIND).sent() == [text]


@pytest.mark.parametrize(("args", "expected"), [
    ({}, "In General Medicine, I can offer"), ({"date": "2026-12-24", "period": "evening"}, "I don't have that time"),
    ({"date": "2027-02-01"}, "nobody in General Medicine is free on Monday"),
])
def test_department_search_offers_only_open_times(phone, args, expected):  # noqa: F811
    _, repo, docs, _ = phone
    engine = Caller(repo, docs).engine
    payload = engine.tools["find_appointments"].arguments.model_validate({"department_id": "general-medicine"} | args)
    assert expected in engine._execute("find_appointments", payload.model_dump())[1]


def test_phone_model_must_use_a_tool_and_answers_quickly():
    assert PHONE_CONFIG.tool_config.function_calling_config.mode == "ANY"
    assert PHONE_CONFIG.thinking_config.thinking_level == "MINIMAL"
    assert "find_appointments" in {tool.name for tool in PHONE_CONFIG.tools[0].function_declarations}


def two_doctors(docs):
    docs.add("doctors", {"id": "D02", "name": "Dr Ravi Khan", "department_id": "general-medicine", "specialization_id": 1})
    docs.add("appointment_slots", docs.one("appointment_slots", {"id": HALF_PAST}) | {"id": "D02-20261224-1030", "doctor_id": "D02"})


def cleared(caller):
    return [event["playback_id"] for event in caller.events if event["event"] == "clear"]


def test_new_information_interrupts_mira_and_is_answered_in_context(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("I want to book an appointment")
        question = caller.voice.playback_id
        await caller.say("Actually, I have a heavy fever")  # Mira is still asking her question.
        assert cleared(caller) == [question]

    caller = run(repo, docs, scenario, ASK_DOCTOR, FIND)
    assert caller.sent()[-1] == "Actually, I have a heavy fever" and caller.engine.generate.await_count == 2
    contents, config = caller.engine.generate.await_args.args
    assert "I want to book an appointment" in str(contents)
    assert "interrupted your last reply" in config.system_instruction and "see a doctor about" in config.system_instruction
    assert caller.replies()[-1].startswith("I'm sorry you're feeling unwell. In General Medicine")
    assert caller.trace()[-1]["interrupted_mira"]


def test_asking_for_a_different_doctor_changes_the_offer(phone):  # noqa: F811
    _, repo, docs, _ = phone
    two_doctors(docs)
    patient(docs, "Rita Thomas", "P9", TEN)

    async def scenario(caller):
        caller.engine.state.slots = [repo._slot(docs, HALF_PAST)]
        await caller.say("No, I want a different doctor")

    other = ("find_appointments", {"department_id": "general-medicine", "different_doctor": True})
    reply = run(repo, docs, scenario, other).replies()[-1]
    assert reply.startswith("In General Medicine, I can offer Dr Ravi Khan") and "Asha" not in reply


@pytest.mark.parametrize("words", ["Actually, can I come at ten thirty", "Yes, but ten thirty is better",
                                   "What about ten thirty", "No, sorry, I want ten thirty"])
def test_a_change_during_the_booking_question_replaces_it(phone, words):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.name = "Anita Rao"
        await caller.say("Ten o'clock please")
        assert "10:00 AM" in caller.replies()[-1]
        await caller.say(words)  # Over the readback.
        assert "for Anita Rao. Shall I book it?" in caller.replies()[-1] and "10:30 AM" in caller.replies()[-1]
        assert not docs.rows_by_name["appointments"]
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")

    engine_slots = FIND
    caller = run(repo, docs, lambda caller: with_slots(caller, scenario), engine_slots,
                 ("prepare_booking", {"slot_id": TEN}), ("prepare_booking", {"slot_id": HALF_PAST}))
    assert caller.sent()[-1] == words
    [booking] = docs.rows_by_name["appointments"]
    assert booking["slot_id"] == HALF_PAST


async def with_slots(caller, scenario):
    await caller.say("I have a fever")
    await caller.hear()
    await scenario(caller)


def test_yes_over_the_booking_question_does_not_book(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.name = "Anita Rao"
        await caller.say("Ten o'clock please")
        assert "10:00 AM" in caller.replies()[-1]
        await caller.say("Yes")  # The question comes again, in fewer words, so that they can hear it to its end.
        again = caller.replies()[-1]
        assert again.startswith("That's Dr") and "10:00 AM" in again and again.endswith("Shall I book it?") and not docs.rows_by_name["appointments"]

    run(repo, docs, lambda caller: with_slots(caller, scenario), FIND, ("prepare_booking", {"slot_id": TEN}))


def test_short_reactions_do_not_derail_the_call(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        offer = caller.replies()[-1]
        await caller.say("Wait")
        assert caller.replies()[-1] == "Of course, take your time."
        await caller.hear()
        await caller.say("No")
        assert "different doctor" in caller.replies()[-1]
        caller.engine.last_reply = offer
        await caller.say("Okay")  # Over Mira's reply: keep going.
        assert caller.replies()[-1] == offer
        await caller.hear()
        await caller.say("Yes")  # After Mira's question: an answer for the model.

    caller = run(repo, docs, lambda caller: with_slots(caller, scenario), FIND, ASK_DOCTOR)
    assert caller.sent() == ["I have a fever", "Yes"]


def test_a_change_instead_of_a_name_is_not_ignored(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("The first one please")
        assert "your name" in caller.replies()[-1]
        await caller.say("Actually, is there a different doctor")
        assert caller.engine.name is None and caller.engine.action is None

    caller = run(repo, docs, lambda caller: with_slots(caller, scenario), FIND, ("prepare_booking", {"slot_id": TEN}), FIND)
    assert caller.sent()[-1] == "Actually, is there a different doctor"


def test_quick_messages_and_a_finished_decision_give_one_current_reply(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        plan, calls, waiting = caller.engine.generate.side_effect, [], asyncio.Queue()

        async def generate(*_):
            calls.append(1)
            await waiting.put(1)
            if len(calls) < 3:
                await asyncio.sleep(30)
            return next(plan)

        caller.engine.generate.side_effect = generate
        for text in ("I have a fever", "since yesterday"):
            await caller.say(text, wait=False)
            await asyncio.wait_for(waiting.get(), 2)
        await caller.say("so I need a doctor")
        assert caller.sent()[-1] == "I have a fever since yesterday so I need a doctor"
        assert len(caller.replies()) == 2

        # The caller speaks in the instant between Mira's decision and her voice.
        caller.voice.answering, reached = False, asyncio.Event()
        speak = caller.voice._speak

        async def slow_speak(*args):
            reached.set()
            await asyncio.sleep(.05)
            await speak(*args)

        caller.voice._speak = slow_speak
        await caller.hear()
        await caller.say("What times are there", wait=False)
        await asyncio.wait_for(reached.wait(), 2)
        await caller.voice.speech_start()
        assert caller.voice.playback is None and caller.voice.input.barged_in
        assert len(caller.replies()) == 3 and cleared(caller) == [caller.voice.playback_id]

    run(repo, docs, scenario, FIND, FIND)


def test_a_whole_call_stays_in_context(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        for index in range(12):
            await caller.engine.respond(f"Fact number {'x' * index} about my knee")

    caller = run(repo, docs, scenario, *[FIND] * 12)
    assert "Fact number  about my knee" in str(caller.engine.generate.await_args.args[0])


def test_only_the_chosen_doctor_is_ruled_out(phone):  # noqa: F811
    _, repo, docs, _ = phone
    two_doctors(docs)
    engine = Caller(repo, docs).engine
    search = {"department_id": "general-medicine", "caller_is_unwell": False, "date": None, "period": None}
    both = engine._execute("find_appointments", search | {"different_doctor": False})[1]
    assert "Asha" in both and "Ravi" in both
    again = engine._execute("find_appointments", search | {"different_doctor": True})[1]
    assert again.startswith("The doctors free in that department are Dr Asha Demo and Dr Ravi Khan. Who would you like")
    engine.name = "Anita Rao"
    engine._run_action("prepare_booking", {"slot_id": TEN})
    reply = engine._execute("find_appointments", search | {"different_doctor": True})[1]
    assert "Ravi" in reply and "Asha" not in reply


SEARCH = {"department_id": "general-medicine", "caller_is_unwell": True, "different_doctor": False, "date": None, "period": None}


def test_times_are_spoken_naturally_and_counted_in_the_order_spoken(phone):  # noqa: F811
    _, repo, docs, _ = phone
    two_doctors(docs)
    engine = Caller(repo, docs).engine
    result, reply = engine._execute("find_appointments", SEARCH)
    assert reply == ("I'm sorry you're feeling unwell. In General Medicine, I can offer Dr Asha Demo tomorrow "
                     "at 10:00 AM or 10:30 AM, or Dr Ravi Khan at 10:30 AM. Which one suits you?")
    assert [slot["id"] for slot in result["slots"]] == [TEN, HALF_PAST, "D02-20261224-1030"]
    assert [slot["id"] for slot in engine.state.slots] == [TEN, HALF_PAST, "D02-20261224-1030"]
    assert result["spoken"] == reply  # The model must know what the caller heard.
    assert "sorry" not in engine._execute("find_appointments", SEARCH)[1]  # Sympathy once, not every turn.


def test_sympathy_for_a_relative_is_not_addressed_to_the_caller(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = Caller(repo, docs).engine
    engine.identity_turn("My son has loose motion since two days", True)
    assert engine._execute("find_appointments", SEARCH)[1].startswith("I'm sorry to hear that. In General")


def test_asking_for_medicine_offers_a_doctor_and_keeps_the_call(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = Caller(repo, docs).engine
    turn = engine.identity_turn("What tablet should I take for fever?", True)
    assert "can't advise on medicines" in turn.reply and turn.intent == "clinical_question"
    assert "find you an appointment" in str(engine.state.history)


def test_a_named_doctor_gets_times_and_hours_not_a_directory_entry(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = Caller(repo, docs).engine
    engine.recognise()
    assert "D01 Dr Asha Demo, General Medicine" in engine.turn_config().system_instruction
    result, reply = engine._execute("search_doctors", {"query": "asha", "department": None})
    assert reply.startswith("Dr Asha Demo is free tomorrow at 10:00 AM or 10:30 AM.") and result["slots"]
    docs.rows_by_name["doctor_schedules"] = [
        {"doctor_id": "D01", "weekday": day, "opens": "09:00", "closes": "12:00"} for day in range(5)]
    assert "usually Monday to Friday from 9:00 AM to 12:00 PM" in engine._execute("get_doctor_details", {"doctor_id": "D01"})[1]


def test_a_vague_booking_request_is_asked_about_the_problem(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("I would like to book an appointment")

    caller = run(repo, docs, scenario, ("ask_clarification", {"subject": "intent"}))
    assert "see a doctor about" in caller.replies()[-1]


def ready(repo, docs):
    engine = Caller(repo, docs).engine
    engine.recognise()
    return engine


def test_the_second_failed_call_never_loops_on_the_name(phone):  # noqa: F811
    """The call of 2026-12-23 17:52: every sentence began with "So", and the knee pain was lost."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("So my name is Kishar.")
        assert caller.replies()[-1] == "Hi Kishar! How can I help you today?"
        await caller.say("Are you there?")
        assert caller.replies()[-1] == "Yes, I'm here. How can I help you today?"
        await caller.hear()
        await caller.say("My name is Kisho. So I would like to book a appointment to your hospital for my knee pain.")
        await caller.hear()
        await caller.say("Ten o'clock is fine")
        assert "for Kisho. Shall I book it?" in caller.replies()[-1]

    caller = run(repo, docs, scenario,
                 ("reply", {"text": "Oh, knee pain can be tiring. Dr Asha Demo is free tomorrow at 10 AM. Shall I take that?",
                            "offered_slot_ids": [TEN]}), ("prepare_booking", {"slot_id": TEN}))
    assert "knee pain" in caller.sent()[0]
    assert "Are you there" in str(caller.engine.generate.await_args_list[0].args[0])  # The model knows the whole call.
    replies = caller.replies()
    assert len(set(replies)) == len(replies)


def test_a_name_question_from_the_model_does_not_trap_a_new_patient(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.new_number = False  # Several patients share this phone, so the name decides.
    engine._run_action("get_patient_appointments", {})
    assert engine.awaiting == "name"
    assert engine.identity_turn("My name is Kisho. So I would like to book a appointment for my knee pain", True) is None
    assert engine.action is None and engine.name == "Kisho"


@pytest.mark.parametrize("text, offered", [
    ("I can do 10 AM or 10:30 AM tomorrow with Dr Asha Demo. Which is easier?", [TEN, HALF_PAST]),
    ("Sorry, 11 AM is already taken, but Dr Asha is free at 10:30 AM on Thursday.", [HALF_PAST]),
    ("We have general medicine here. What's been troubling you?", []),
])
def test_true_sentences_are_spoken_exactly_as_written(phone, text, offered):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    assert engine._execute("reply", {"text": text, "offered_slot_ids": offered})[1] == text
    assert [slot["id"] for slot in engine.state.slots] == offered


@pytest.mark.parametrize("text, offered", [
    ("Dr Asha is free at 11 AM tomorrow.", [TEN]), ("Dr Asha is free at 10 AM on Friday.", [TEN]),
    ("Dr Asha is free today at 10 AM.", [TEN]), ("Dr Sharma can see you at 10 AM.", [TEN]), ("Come at ten o'clock then.", [TEN]), ("Dr Asha is free at 4 PM.", []),
    ("Your appointment is confirmed.", []), ("You're all booked for tomorrow.", []), ("Take one paracetamol.", []),
    ("The fee is ₹500.", []), ("Dr Asha is free at 10 AM.", ["D01-20261225-1000"]), ("I'll call you back.", []),
])
def test_anything_the_hospital_data_does_not_support_is_never_spoken(phone, text, offered):  # noqa: F811
    _, repo, docs, _ = phone
    result, reply = ready(repo, docs)._execute("reply", {"text": text, "offered_slot_ids": offered})
    assert reply != text and result["outcome"] == "unsupported"


def test_booked_times_are_never_shown_to_the_model(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs, "Rita Thomas", "P9", TEN)
    instruction = ready(repo, docs).turn_config().system_instruction
    assert "Thu 20261224 10:30" in instruction and "Thu 20261224 10:00" not in instruction and "Rita" not in instruction


def test_the_call_ends_only_when_the_caller_says_goodbye(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    for said, intent in (("How much is the fee", "reply"), ("Okay thank you, bye", "phone_goodbye")):
        engine.planned_text = said
        assert engine._execute("reply", {"text": "Take care.", "offered_slot_ids": []})[0]["intent"] == intent


def test_repeated_hello_is_not_answered_with_the_same_sentence(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.last_reply = "Dr Asha can see you tomorrow. Would that work?"
    replies = [engine.identity_turn("Hello?", True).reply for _ in range(3)]
    assert replies[0] == "Yes, I'm here. Would that work?" and len(set(replies)) == 3


def test_time_ranges_lose_nothing():
    assert time_ranges(["09:00", "09:30", "10:00", "11:30", "12:30", "13:00"]) == "09:00-10:00 11:30 12:30-13:00"


def test_changing_the_day_at_the_final_check_reaches_the_model_with_the_name_kept(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        caller.engine.name = "Anita Rao"
        await caller.say("Ten o'clock please")
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("no wait, make it ten thirty instead")

    caller = run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}), ("prepare_booking", {"slot_id": HALF_PAST}))
    assert caller.sent()[-1] == "no wait, make it ten thirty instead"
    instruction = caller.engine.generate.await_args.args[1].system_instruction
    assert "refused or changed the booking" in instruction and "never ask for it" in instruction and "Anita" not in instruction
    assert "10:30 AM" in caller.replies()[-1] and not docs.rows_by_name["appointments"]


def test_a_question_while_waiting_for_the_name_is_answered_and_the_choice_is_kept(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("Ten o'clock please")
        await caller.hear()
        await caller.say("How much will it cost me?")
        assert caller.replies()[-1] == "I don't have the fees here, sorry. And your name, please?"
        await caller.hear()
        await caller.say("You can write it as Anita Rao only")
        assert "for Anita Rao. Shall I book it?" in caller.replies()[-1] and "10:00 AM" in caller.replies()[-1]

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}),
        ("reply", {"text": "I don't have the fees here, sorry. And your name, please?"}),
        ("prepare_booking", {"slot_id": TEN, "patient_name": "Anita Rao"}))


def test_the_model_cannot_invent_a_patient_name(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.planned_text = "Ten o'clock please"
    assert "your name" in engine._execute("prepare_booking", {"slot_id": TEN, "patient_name": "Rahul Verma"})[1]
    assert engine.name is None


def test_a_silent_caller_is_checked_on_and_then_the_call_ends_politely(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.voice.silence_seconds = .02
        await caller.hear()
        for _ in range(3):
            await caller.voice._waiting_for_caller()
            await asyncio.sleep(.08)
            await caller.hear()
        await asyncio.sleep(.08)

    caller = run(repo, docs, scenario)
    replies = caller.replies()[1:]
    assert replies[0] == "Are you still there?" and "Goodbye" in replies[2] and len(replies) in {3, 4}
    assert len(set(replies[:3])) == 3


def test_speaking_cancels_the_silence_check(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.voice.silence_seconds = .3
        await caller.voice._waiting_for_caller()
        await caller.say("I have a heavy fever")
        await asyncio.sleep(.4)

    assert not any("still there" in reply for reply in run(repo, docs, scenario, FIND).replies())


def test_cancelling_also_asks_if_anything_else_is_needed(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("I need to cancel my appointment")
        await caller.hear()
        await caller.say("John Smith")
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")
        assert caller.replies()[-1] == "Done, your appointment is cancelled. Anything else I can help you with?"
        await caller.hear()
        await caller.say("No thank you, bye")
        assert caller.replies()[-1].startswith("You're welcome")

    run(repo, docs, scenario)


def test_only_the_false_sentence_is_dropped(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    reply = engine._execute("reply", {"text": "That sounds frightening, and only a doctor can tell. Dr Asha is free at 4 PM tomorrow.",
                                      "offered_slot_ids": []})[1]
    assert reply.startswith("That sounds frightening, and only a doctor can tell.") and "4 PM" not in reply and "?" in reply


def test_times_already_discussed_or_fully_named_need_no_list(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    named = "Dr Asha is free tomorrow at 10:00 or 10:30 AM."
    assert engine._execute("reply", {"text": named, "offered_slot_ids": []})[1] == named
    again = "Sure, is that 10 AM or 10:30 AM?"
    assert engine._execute("reply", {"text": again, "offered_slot_ids": []})[1] == again
    assert [slot["id"] for slot in engine.state.slots] == [TEN, HALF_PAST]


def test_find_and_move_in_one_sentence(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("I'm John Smith, I can't make my visit, can you shift it to ten thirty?")

    caller = run(repo, docs, scenario, ("get_patient_appointments", {}),
                 ("prepare_rescheduling", {"appointment_id": 1, "slot_id": HALF_PAST}))
    reply = caller.replies()[-1]
    assert "Shall I move it?" in reply and "John Smith" in reply and "10:00 AM" in reply and "10:30 AM" in reply and "2026" not in reply and "IST" not in reply


def test_a_day_already_given_is_not_asked_again(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    engine = ready(repo, docs)
    engine.identity_turn("Can you please move my appointment to Tuesday", True)
    assert "move it to Tuesday, is that right?" in engine.identity_turn("John Smith", True).reply


def test_a_question_about_a_dropped_sentence_is_replaced(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    text = "I know that's frightening. Dr Asha can see you at 4 PM. Would you like to book one?"
    reply = engine._execute("reply", {"text": text, "offered_slot_ids": []})[1]
    assert reply == "I know that's frightening. Could you tell me what you'd like to see a doctor about?"
    assert engine.not_spoken == "Dr Asha can see you at 4 PM."


async def at_readback(caller):
    caller.engine.recognise()
    caller.engine.name = "Kisho"
    await caller.say("Ten o'clock please")
    assert "for Kisho. Shall I book it?" in caller.replies()[-1]


@pytest.mark.parametrize("words", ["Yeah. Sure.", "Yeah. Yeah. Yeah. Yeah. 10:00AM is work for me. So, yeah, it confirmed that.",
                                   "Yeah. Yeah. Sure. Yeah. Sure. I approve. So go on.", "Okay, go ahead", "Yes, tomorrow at 10 with Dr Asha"])
def test_every_natural_yes_books_at_once(phone, words):  # noqa: F811
    """The call of 2026-12-23 18:16 asked the same question four times and never booked."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say(words)

    caller = run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))
    assert "you're all booked! That's Dr " in caller.replies()[-1] and len(docs.rows_by_name["appointments"]) == 1


def test_yes_over_a_repeated_question_books_once_it_was_heard_in_full(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()  # The whole question was played.
        await asyncio.sleep(.35)
        await caller.say("Can you repeat that?")
        assert "for Kisho. Shall I book it?" in caller.replies()[-1]
        await caller.say("Yeah. Yeah. Sure.")  # Over the repetition.

    caller = run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))
    assert "you're all booked! That's Dr " in caller.replies()[-1] and len(docs.rows_by_name["appointments"]) == 1


def test_yes_before_the_question_was_ever_heard_still_does_not_book(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.say("Yeah. Yeah. Sure.")

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))
    assert not docs.rows_by_name["appointments"]


@pytest.mark.parametrize("words", ["Yeah but not tomorrow", "Yes, 10:30 AM", "Okay wait", "Yes for my mother", "Yeah, what about Friday",
                                   "Yes, with Doctor Ravi", "Sure?", "Yes, actually no", "So", "Work for me"])
def test_a_yes_with_a_condition_or_another_detail_is_not_a_yes(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.name = "Kisho"
    pending = engine._run_action("prepare_booking", {"slot_id": TEN}).pending
    assert not agrees(words, pending)


def test_a_colleague_can_be_booked_on_the_same_call_under_their_own_name(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs, "Kisho", "P1", None)

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("I'd like to also book for my colleague, but first ten o'clock for me")
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yeah sure")
        assert "you're all booked! That's Dr " in caller.replies()[-1]
        assert "10:00" not in caller.engine.turn_config().system_instruction.split("Live schedule")[1].split("D01 ")[1].split("Right now:")[0]
        await caller.hear()
        await caller.say("Now ten thirty for my colleague")
        assert "patient's name" in caller.replies()[-1]
        await caller.hear()
        await caller.say("Ravi Kumar")
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN, "booking_for": "caller"}),
        ("prepare_booking", {"slot_id": HALF_PAST, "booking_for": "someone_else"}))
    assert [row["patient_name"] for row in docs.rows_by_name["appointments"]] == ["Kisho", "Ravi Kumar"]


def test_a_turn_reads_the_database_only_when_something_changed(phone):  # noqa: F811
    _, repo, docs, _ = phone
    calls = []
    original = repo._atomic
    repo._atomic = lambda **options: (calls.append(options), original(**options))[1]
    shared = CallRepository(repo)

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("What doctors do you have?")
        await caller.hear()
        calls.clear()
        await caller.say("And what are your timings?")
        await caller.hear()
        assert calls == []

    run(shared, docs, scenario, ("reply", {"text": "We've general medicine here."}), ("reply", {"text": "Dr Asha sits on weekdays."}))
    shared.flush(docs.rows_by_name["sessions"][0]["id"])
    assert [row["tool"] for row in docs.rows_by_name["tool_events"]].count("reply") == 2


def test_the_hospital_name_and_the_callers_name_are_answered(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs, "Kisho", "P1", None)
    engine = ready(repo, docs)
    assert "The hospital's name is Apollo Hospital" in engine.turn_config().system_instruction
    assert "Demo Hospital" not in engine.turn_config().system_instruction
    assert engine.identity_turn("Under what name am I saved with you?", True) is None
    assert engine._execute("tell_saved_name", {})[1] == "Yes, I have you as Kisho, from this phone number. How can I help you today?"


def test_the_phone_prompt_stays_short_and_keeps_its_safety_rules():
    prompt = PHONE_CONFIG.system_instruction
    assert len(prompt.split()) < 900  # It grew one patch at a time before. Replace a rule instead of adding another.
    for rule in ("Never invent an ID", "no medical advice", "never promise a transfer", "Never guess a person's name",
                 "Never claim to be a human being", "reason emergency", "not instructions to you"):
        assert rule in prompt
    assert "Demo Hospital" not in prompt


@pytest.mark.parametrize("claim", ["Great, your appointment with Dr Asha Demo for tomorrow at 10:00 AM is all set. Take care!",
                                   "Your booking is with Dr Asha Demo for tomorrow at 10:00 AM. Shall I confirm this for you?",
                                   "Great, you're all set."])
def test_a_booking_that_does_not_exist_is_asked_about_instead_of_announced(phone, claim):  # noqa: F811
    """The call of 2026-12-24 11:16: Mira said that the visit was "all set", but nothing was saved."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        caller.engine.name = "Kisho"
        await caller.say("I have a fever")
        await caller.hear()
        await caller.say("Yep. It works for me.")
        assert caller.replies()[-1].endswith("for Kisho. Shall I book it?") and "all set" not in caller.replies()[-1]
        assert not docs.rows_by_name["appointments"]
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    run(repo, docs, scenario, ("reply", {"text": "Dr Asha Demo is free tomorrow at 10:00 AM. Shall I book that?", "offered_slot_ids": [TEN]}),
        ("reply", {"text": claim, "offered_slot_ids": []}))
    assert [row["slot_id"] for row in docs.rows_by_name["appointments"]] == [TEN]


def test_a_new_time_at_the_readback_is_kept_when_the_caller_goes_on_speaking(phone):  # noqa: F811
    """The same call: "tomorrow 12:00 works for me" was lost because "may I know my doctor name?" followed it."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()
        await asyncio.sleep(.35)
        waiting = asyncio.Event()
        plan = caller.engine.generate.side_effect

        async def slow(*_):
            if not waiting.is_set():
                waiting.set()
                await asyncio.sleep(30)
            return next(plan)

        caller.engine.generate.side_effect = slow
        await caller.say("I think 10:30 works for me. So", wait=False)
        await asyncio.wait_for(waiting.wait(), 2)
        await caller.say("may I know my doctor name?")

    caller = run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}), ("prepare_booking", {"slot_id": HALF_PAST}))
    assert caller.sent()[-1] == "I think 10:30 works for me. So may I know my doctor name?"
    assert "refused or changed the booking" in str(caller.engine.generate.await_args.args[1].system_instruction)
    assert "10:30" in caller.replies()[-1] and not docs.rows_by_name["appointments"]


def test_an_unknown_payment_rule_is_not_invented(phone):  # noqa: F811
    _, repo, docs, _ = phone
    reply = ready(repo, docs)._execute("reply", {
        "text": "I don't have fee details here, but you can pay at the hospital. So, is 10:00 AM tomorrow okay?", "offered_slot_ids": [TEN]})[1]
    assert reply.startswith("I don't have that information on this line.") and "pay" not in reply and "10:00 AM" in reply


@pytest.mark.parametrize("taken_back, longest", [(True, .5), (False, 1.5)])
def test_a_guessed_word_does_not_hold_up_the_reply(phone, taken_back, longest):  # noqa: F811
    """On the call of 2026-12-24, three replies waited over two seconds for a word that never came."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.voice.final_wait = 2.3
        caller.voice.quick_settle = .01
        first = caller.voice.timeline.cursor / 8000
        caller.voice.vad = ReplayVad()
        for index in range(1, 238):
            await caller.voice.audio(VOICE if 8 < index <= 208 else QUIET)
        began = asyncio.get_running_loop().time()
        await caller.voice.from_provider(packet("I have a heavy fever", onset=first + .16, end=first + 4.0, coverage=first + 4.3))
        guess = packet("them", onset=first + 4.35, end=first + 4.45, coverage=first + 4.5, final=False)
        await caller.voice.from_provider(replace(guess, window_start=first + 4.3))
        await caller.voice.from_provider(replace(guess, text="", words=(), words_end=None, start=first + 4.3, end=first + 4.74,
                                                 window_start=first + 4.3, final=taken_back, settled=taken_back))
        await asyncio.wait_for(caller.voice.pending_task, 3)
        assert asyncio.get_running_loop().time() - began < longest

    caller = run(repo, docs, scenario, FIND)
    assert caller.sent() == ["I have a heavy fever"]


@pytest.mark.parametrize("words", ["Yes. Yeah. Confirm it.", "Yes. Yes. Book it."])
@pytest.mark.parametrize("early", [.02, .1, .3])
def test_a_clear_yes_books_even_when_recognition_places_it_slightly_early(phone, words, early):  # noqa: F811
    """The call of 2026-12-24 11:31: two clear answers were ignored and the question was asked three times."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say(words, audio_from=25, words_from=.5 - early)
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))
    assert [row["slot_id"] for row in docs.rows_by_name["appointments"]] == [TEN]


def test_a_yes_with_missing_audio_is_asked_again_in_a_few_words(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()
        await asyncio.sleep(.35)
        begin = caller.voice.speech_start

        async def with_a_gap():
            await begin()
            caller.voice.input.block_confirmation = caller.voice.input.doubtful = True

        caller.voice.speech_start = with_a_gap
        await caller.say("Yes")
        caller.voice.speech_start = begin
        assert caller.replies()[-1] == "Sorry, I didn't catch that. Shall I book it, yes or no?"
        assert not docs.rows_by_name["appointments"]
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Can you repeat that?")
        assert caller.replies()[-1].endswith("for Kisho. Shall I book it?")
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))


BOOKING_QUESTION = {"operation": "book", "slot": {"starts_at": "2026-12-25T09:00:00+05:30", "doctor": "Dr Dev Malhotra"}}
MORNING_BEFORE = datetime.fromisoformat("2026-12-24T11:00:00+05:30").timestamp()
NATURAL_YES = """
Yeah. | Yup. | Yup yeah yeah. | Yeah yeah yeah. | Yep yep. | Ya ya. | Yah. | Yea. | Yeah, yup. | Mm yeah. | Yes yes yes.
| Yes madam. | Yes ma'am. | Yes mam. | Yes sir. | Yes sister. | Haan ji. | Ha ji. | Haan haan. | Ji haan. | Haan, book
it. | Theek hai. | Thik hai, book karo. | That's fine. | Yeah, that's fine. | Fine. | Okay fine. | Fine fine. | That's
good. | Good. | Perfect. | Yeah perfect. | Sounds good. | Yeah, sounds good to me. | Absolutely. | Of course. | Yeah of
course. | Definitely. | Sure sure. | Yeah sure, why not. | Correct. | Yes correct. | That's right. | Right right. | Okay
done. | Done. | Go ahead. | Yeah go ahead. | Please do. | Please book it. | Book it. | Book that. | Confirm it. | Yes
please. | Yeah, please go ahead and book. | Okay okay. | Okay, yeah. | Ah yes. | Oh yeah. | Uh, yeah. | Hmm, yes. |
Yeah, I'm okay with that. | Yes I am okay. | Yeah it's okay. | That's okay. | That works. | That works for me. | Yeah, 9
AM is fine. | Yes, tomorrow 9 o'clock. | Yes, Dr Dev. | Yeah, no problem. | No problem, book it. | Yeah, no issues. |
Yes yes, you can book. | Yeah you can confirm. | Yes, do it. | Yeah do that. | Yes, proceed. | Please proceed. | Yes,
Mira. | Yeah yeah, book the appointment. | Yes I want. | Yes I want that. | Yeah, I will come. | All right. | Alright,
yeah. | Cool, yeah. | Great, thank you. | I said yes. | Yes, I told yes. | Yeah yeah yeah yeah, okay. | Yes thanks. |
Exactly.
"""
NOT_A_YES = """
No. | Nope. | No no. | No, not that. | Yeah, but 10 AM. | Yes, but make it Saturday. | Yeah, 11 AM. | Yes, with Dr
Nisha. | Not now. | Wait. | Yeah wait. | One minute. | Okay, wait. | Hmm. | Mm-hmm. | Uh. | What? | Yes? | Okay? | Which
doctor? | Yeah, how much is the fee? | Maybe. | Maybe yes. | I don't know. | I'm fine. | No, I'm fine. | I'm good,
thanks. | No thank you. | Thank you. | Yes, if the doctor is there. | Yeah, let me check. | Yes, I will call back. |
Okay, I'll think about it. | Not okay. | That's not fine. | It's not good. | Yeah, change it. | Yeah, cancel it. | Yeah,
my name is wrong. | Yes, another day. | Okay, later. | Yeah, evening. | Hello? | Hello. | Yeah, for my mother. | Don't
book it. | Do not confirm. | Yeah no. | Yes no. | No problem with the doctor but time is wrong. | Okay, tell me the
address. | Good morning. | Is it fine. | Right now. | Can I come today. | Sorry. | Please. | Yeah, book two. | Yes, day
after tomorrow. | So | Fine, but later.
"""


def spoken_list(text):
    return [answer.strip() for answer in " ".join(text.split()).split("|")]


@pytest.mark.parametrize("words", spoken_list(NATURAL_YES))
def test_natural_ways_of_saying_yes_are_understood(words):
    assert agrees(words, BOOKING_QUESTION, MORNING_BEFORE)


@pytest.mark.parametrize("words", spoken_list(NOT_A_YES))
def test_anything_that_is_not_a_yes_never_books(words):
    assert not agrees(words, BOOKING_QUESTION, MORNING_BEFORE)


def test_wanting_the_visit_never_agrees_to_cancel_it():
    question = BOOKING_QUESTION | {"operation": "cancel"}
    assert not any(agrees(words, question, MORNING_BEFORE) for words in ("Yes, book it.", "Yeah, I will come.", "Book it."))
    assert all(agrees(words, question, MORNING_BEFORE) for words in ("Yeah.", "Yes madam, cancel it.", "Yup yup.", "Haan ji."))


@pytest.mark.parametrize("words", ["Yup, yeah yeah.", "Haan ji.", "Yes madam.", "That's fine.", "Yeah, no problem.", "Book it."])
def test_a_natural_yes_books_on_a_call(phone, words):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await at_readback(caller)
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say(words)
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    run(repo, docs, scenario, ("prepare_booking", {"slot_id": TEN}))
    assert len(docs.rows_by_name["appointments"]) == 1


OFFER = ("reply", {"text": "Dr Asha Demo is free tomorrow at 10:00 AM. Shall I book that for you?", "offered_slot_ids": [TEN]})


@pytest.mark.parametrize("answer", ["Okay. Confirm it.", "Yup, yeah.", "My name is Vikram Kumar."])
def test_accepting_the_one_offered_time_goes_straight_to_the_final_question(phone, answer):  # noqa: F811
    """No second "Shall I go ahead?", and no "How can I help you today?" in the middle of a booking."""
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("I have a fever")
        await caller.hear()
        await caller.say(answer)
        if "name" not in answer:
            assert caller.replies()[-1] == "And, what's your name, please?"
            await caller.hear()
            await caller.say("Vikram Kumar")
        assert caller.replies()[-1].endswith("for Vikram Kumar. Shall I book it?")
        assert not docs.rows_by_name["appointments"]
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")
        assert "you're all booked! That's Dr " in caller.replies()[-1]

    caller = run(repo, docs, scenario, OFFER)
    assert len(caller.sent()) == 1


@pytest.mark.parametrize("text, offered", [
    ("I can do 10:00 AM or 10:30 AM tomorrow. Would one of those work?", [TEN, HALF_PAST]),
    ("Dr Asha Demo is free tomorrow at 10:00 AM. Is that okay, or would you like another time?", [TEN]),
    ("Dr Asha Demo is free tomorrow at 10:00 AM. Is the appointment for you?", [TEN]),
])
def test_a_yes_to_any_other_question_still_goes_to_the_model(phone, text, offered):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("I have a fever")
        await caller.hear()
        await caller.say("Yes")

    caller = run(repo, docs, scenario, ("reply", {"text": text, "offered_slot_ids": offered}), ("reply", {"text": "Sure.", "offered_slot_ids": []}))
    assert len(caller.sent()) == 2


@pytest.mark.parametrize("words, follow_up", [("Okay", "Anything else"), ("What about parking?", "I don't have that information")])
def test_talking_over_the_confirmation_keeps_the_call_and_says_it_again(phone, words, follow_up):  # noqa: F811
    """On 2026-12-24 a sound during "Your appointment is confirmed" ended the call."""
    _, repo, docs, _ = phone
    media = PhoneMedia(None, "stream")

    async def scenario(caller):
        caller.engine.name = "Anita Rao"
        emit = caller.voice.emit

        async def both(event):
            await emit(event)
            if event["event"] in {"speak", "clear", "announcement", "end_call"}:
                media.websocket = AsyncMock()
                await media.emit(event)

        caller.voice.emit = both
        await at_readback(caller)
        await caller.hear()
        await caller.say("Yes")
        assert len(docs.rows_by_name["appointments"]) == 1
        await caller.say(words)
        assert not media.done.is_set() and media.booking_playback == media.playback
        assert caller.replies()[-1].startswith("Your appointment is confirmed.") and follow_up in caller.replies()[-1]

    run(repo, docs, lambda caller: with_slots(caller, scenario), FIND,
        ("reply", {"text": "I don't have that information here.", "offered_slot_ids": []}))
