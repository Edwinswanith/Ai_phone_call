"""Three defects that were left after the corrections of 30 December 2026.

1. The time of a symptom became a wish for a visit. 2. Asking, refusing or an offer that was cut off still prepared a visit. 3. A broken voice note was spoken.
The model is scripted, and often wrong on purpose. The real Google SDK builds the requests where that matters, and nothing leaves this computer.
"""

import asyncio
from dataclasses import replace
from datetime import date

import pytest

from app.services.mira_gemini import function_reply
from app.voice.mira_expressive import split_notes
from app.voice.mira_phone_identity import MISSED
from app.voice.mira_prompt import PHONE_PROMPT
from app.voice.mira_visit import note_request, rule_note
from app.voice.mira_wishes import Wish, read_wish
from test_mira_change_range import vikram
from test_mira_natural_conversation import HALF, KNEE, NINE, ONE, PARKING, TEN, TURNED, TWO, book, pending, played, says, speak, spoken_line, talk, tell
from test_mira_phone import phone  # noqa: F401
from test_mira_prompt_audit import connected, instruction, no_network, reply  # noqa: F401
from test_mira_prompt_regressions import ASK_WHEN, COLD, JOKE, SAD, THREE, dynamic, feels, move, moving, performed, sent

TODAY, TOMORROW = date(2026, 12, 24), date(2026, 12, 25)
ELEVEN = "D06-20261225-1100"


def hours(wish):
    return wish.times, wish.after, wish.before, wish.refused_times


NO_HOURS = (), None, None, frozenset()


# ------------------------------------------------------------ 1. Times of the past

HISTORY = [
    ("My back pain got worse at 12:30 AM.", "12:30 AM"), ("At 12:30 AM my knee started hurting.", "12:30 AM"), ("I developed a fever at 12:30 AM.", "12:30 AM"),
    ("I felt pain at 12:30 AM.", "12:30 AM"), ("I noticed the pain at 12:30 AM.", "12:30 AM"), ("I was vomiting at 12:30 AM.", "12:30 AM"),
    ("My knee was hurting from 12:30 AM to 2 AM.", "12:30 AM to 2 AM"), ("The pain woke me up between 12:30 AM and 2 AM.", "12:30 AM and 2 AM"),
    ("I took my medicine at 12 AM and 6 AM.", "12 AM and 6 AM"), ("My pain was severe between 12:30 AM and 2 AM.", "12:30 AM and 2 AM"),
    ("At 10 AM, my knee started hurting badly.", "10 AM"), ("Around 6 AM I felt dizzy and I vomited.", "6 AM"), ("The fever came back at 11 PM.", "11 PM"),
    ("My back pain became unbearable after 9 PM.", "9 PM"), ("i had fever at 1 am", "1 am"), ("My stomach pain increased around 3 AM", "3 AM"),
    ("I couldn't sleep from 1 AM to 4 AM because of the pain.", "1 AM to 4 AM"), ("Between 2 AM and 4 AM the pain was very bad.", "2 AM and 4 AM"),
    ("The pain gets worse after 10 PM.", "10 PM"), ("My knee was hurting. It was from 1 AM to 3 AM.", "1 AM to 3 AM"),
    ("I got an injection at 5 PM for the pain", "5 PM"), ("From 10 PM to 2 AM my back was paining.", "10 PM to 2 AM")]


@pytest.mark.parametrize("words, kept", HISTORY)
def test_the_time_of_a_symptom_is_no_wish(phone, words, kept):  # noqa: F811
    call = talk(phone, ASK_WHEN)
    says(call, words)
    engine = call.engine
    assert hours(read_wish(words, TODAY)) == NO_HOURS and not read_wish(words, TODAY).days
    assert hours(engine.wish) == NO_HOURS and hours(engine.asked) == NO_HOURS and not engine.refused_slots and pending(call) is None
    assert kept in engine.visit_words[-1][0] and kept in note_request(engine.visit_words)[0].parts[0].text
    if engine.generate.await_count:
        told = dynamic(engine.generate.await_args.args[1])
        assert kept in sent(call) and "AM means" not in told and "only after" not in told and "only before" not in told


@pytest.mark.parametrize("words, wish, days", [
    ("My pain started at 12:30 AM. Tomorrow after 11 AM is fine.", ((), 660, None), {TOMORROW}),
    ("At 12:30 AM my knee started hurting. Can I come tomorrow at 10 AM?", ((600,), None, None), {TOMORROW}),
    ("at 12:30 am my knee started hurting can i come tomorrow at 10 am", ((600,), None, None), {TOMORROW}),
    ("My back pain got worse at 12:30 AM. Can I come tomorrow at 12:30 PM?", ((750,), None, None), {TOMORROW}),
    ("My knee was hurting between 1 AM and 3 AM. Can I come tomorrow between 10 AM and 11 AM?", ((), 600, 660), {TOMORROW}),
    ("My pain started at 12:30 AM. I want to come tomorrow between 10 AM and 12 PM.", ((), 600, 720), {TOMORROW}),
    ("I want to come tomorrow at 10 AM because my pain got worse at 12:30 AM", ((600,), None, None), {TOMORROW}),
    ("I felt pain at 2 AM and tomorrow 11 AM is fine", ((660,), None, None), {TOMORROW}),
    ("I was vomiting at 6 AM but 11 AM is okay for me", ((660,), None, None), set()),
    ("My fever came back at 11 PM, so please give me 10 AM tomorrow", ((600,), None, None), {TOMORROW}),
    ("My knee is paining. Tomorrow at 10 AM would be fine.", ((600,), None, None), {TOMORROW}),
    ("I have taken leave tomorrow at 10 AM.", ((600,), None, None), {TOMORROW}), ("I want to come tomorrow at 10 AM.", ((600,), None, None), {TOMORROW}),
    ("Tomorrow after 11 AM.", ((), 660, None), {TOMORROW}), ("I can come between 10 AM and 12 PM.", ((), 600, 720), set()), ("I am free after lunch.", ((), 780, None), set()),
    ("Actually, make it 11 AM.", ((660,), None, None), set()), ("Tomorrow at 12 noon.", ((720,), None, None), {TOMORROW}), ("Tomorrow at 12:30 PM.", ((750,), None, None), {TOMORROW}),
    ("Tomorrow after 12:30AM.", ((), 750, None), {TOMORROW}), ("My knee is hurting a lot, 10 AM tomorrow", ((600,), None, None), {TOMORROW}),
    ("I have fever, can I come at 5 PM", ((1020,), None, None), set()), ("I had fever, is 10 AM available?", ((600,), None, None), set()),
    ("I was hoping to come at 10 AM for my knee pain", ((600,), None, None), set())])
def test_only_the_visit_makes_a_wish(phone, words, wish, days):  # noqa: F811
    found = read_wish(words, TODAY)
    assert (found.times, found.after, found.before) == wish and found.days == days
    call = talk(phone, ASK_WHEN)
    says(call, words)
    asked = call.engine.asked
    assert (asked.times, asked.after, asked.before) == wish and asked.days == days
    assert not call.engine.generate.await_count or "AM means" not in dynamic(call.engine.generate.await_args.args[1]) or "12:30AM" in words


def test_a_time_they_refuse_is_still_refused():
    assert read_wish("I cannot come at 9 AM.", TODAY).refused_times == {540}
    assert read_wish("My knee pain got worse at 2 AM. I can't come at 9 AM.", TODAY).refused_times == {540}


@pytest.mark.parametrize("detail", ["My pain became worse at 12:30 AM.", "My back pain got worse at 12:30 AM.", "The pain woke me up between 12:30 AM and 2 AM."])
def test_a_medical_detail_keeps_the_time_they_asked_for(phone, detail):  # noqa: F811
    call = talk(phone, ASK_WHEN, ASK_WHEN)
    says(call, "I have back pain. I want to come tomorrow at 10 AM.")
    before = call.engine.asked
    assert before.times == (600,) and before.days == {TOMORROW}
    says(call, detail)
    assert call.engine.asked == before and not call.engine.refused_slots and pending(call) != "D05-20261225-1230"
    assert "12:30 PM" not in dynamic(call.engine.turn_config())


def test_midnight_and_not_noon_is_never_an_afternoon_visit(phone):  # noqa: F811
    noon = "D05-20261225-1230"
    call = talk(phone, tell("Dr Vikram Balan is free tomorrow at 12:30 PM. Would that work?", noon), book(noon))
    says(call, "My knee is paining, I want to come tomorrow at 12:30 AM.", "I mean midnight, not noon.")
    assert pending(call) is None and not call.booked() and 750 not in call.engine.asked.times and "12:30 PM. Offer that first" not in dynamic(call.engine.turn_config())
    assert not read_wish("I mean midnight, not noon", TODAY).names_time


def test_a_symptom_time_is_not_the_time_that_is_answered(phone):  # noqa: F811
    call = talk(phone, tell("Tomorrow morning is fully booked."))
    call.engine.ask_when = False
    answer = says(call, "My knee pain got worse at 12:30 AM. What is free tomorrow morning?")[0]
    assert "12:30 AM isn't free" not in answer


def test_the_visit_note_keeps_every_time():
    turns = [("My back pain got worse at 12:30 AM. Can I come tomorrow at 12:30 PM?", False)]
    assert "12:30 AM" in rule_note(turns)["description"]


# ------------------------------------------------------------ 2. Asking, refusing, and choosing

ASKING = [
    "Don't book the second one, just repeat it.", "Can you remind me of the second time before I book?", "Can you tell me what time the second one was before I book?",
    "Please repeat the second one before I take it.", "Did you say the second one was 9:30 AM?", "I missed the second one, what time was it?",
    "Can you tell me the second time, I will decide later.", "Can you tell me if I can book the second one?", "Was it 9:30 for the second one?",
    "First tell me the second time, then I'll decide.", "Could you repeat the second slot", "dont book the second one just repeat it", "was it 9:30 for the second one",
    "Before I book, what was the second one?", "I'm not booking yet, just tell me the second time", "Please do not book it, tell me the second time again",
    "I want to know the second time before I confirm", "Tell me the second one, then I'll let you know.", "What time was the second one? Don't book it yet.",
    # Wordings that were tried only after the rules were written.
    "So the second one is 9:30, right?", "Is the second one still free?", "Is the second one with Dr Meera?", "Sorry can you say the second one once more",
    "Nothing now, just wanted to know the second time", "Do not confirm the second one, tell me the time only"]


@pytest.mark.parametrize("words", ASKING)
@pytest.mark.parametrize("model", [NINE, HALF])
def test_asking_never_prepares_a_visit(phone, words, model):  # noqa: F811
    call = talk(phone, TWO, book(model), book(NINE))
    answer = says(call, KNEE, words)[1]
    assert pending(call) is None and not call.booked() and "9:30 AM" in answer and "9:00 AM" not in answer and "shall i" not in answer.lower()
    engine = call.engine
    assert [slot["id"] for slot in engine.offer.slots] == [NINE, HALF] and not engine.awaiting and not engine.asked.times and engine.generate.await_count <= 2
    says(call, "The first one, please")
    assert pending(call) == NINE and not call.booked()


@pytest.mark.parametrize("words", [
    "Don't book anything yet.", "Let me think about the second one.", "I will decide later.", "Please don't book it now", "do not book anything", "I haven't decided yet",
    "No no, don't book that", "I need to think about it",
    "Hmm the second one, let me see my calendar first", "I'll call you back about the second one",
    "Can you hold on before booking the second one", "I'm just checking, don't book anything"])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_not_yet_prepares_nothing_and_keeps_the_offer(phone, words, model):  # noqa: F811
    call = talk(phone, TWO, book(model), book(model))
    answer = says(call, KNEE, words)[1]
    assert pending(call) is None and not call.booked() and answer.strip() and not call.engine.awaiting
    says(call, "Okay, the second one")
    assert pending(call) == HALF and not call.booked()


@pytest.mark.parametrize("words", ["second one, but my husband has to agree", "If my son can drive me I'll take the second one"])
def test_a_condition_prepares_nothing(phone, words):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    says(call, KNEE, words)
    assert pending(call) is None and not call.booked() and not call.engine.awaiting


@pytest.mark.parametrize("words, never", [("Please don't book the first one.", NINE), ("I don't want the second one", HALF), ("The first one doesn't work", NINE), ("Leave the second one", HALF),
                                          ("I can't take the second slot", HALF)])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_refusing_one_time_does_not_choose_the_other(phone, words, never, model):  # noqa: F811
    call = talk(phone, TWO, book(model))
    answer = says(call, KNEE, words)[1]
    assert pending(call) is None and not call.booked() and "?" in answer


@pytest.mark.parametrize("offer, words, meant", [
    (TWO, "Book the second one.", HALF), (TWO, "Can you book the second one?", HALF), (TWO, "The second one works for me.", HALF), (TWO, "I'll take the first one.", NINE),
    (TWO, "Don't book the first one. Book the second.", HALF), (TWO, "The first one doesn't work. The second one is fine.", HALF), (TWO, "Actually, make it the earlier one.", NINE),
    (TURNED, "The first one.", HALF), (TURNED, "The later one.", HALF), (TWO, "Don't worry, book the second one", HALF), (TWO, "Why don't you book the second one", HALF),
    (TWO, "don't book the first one book the second one", HALF), (TWO, "Not the first one, the second one", HALF), (TWO, "Book the second one, not the first one", HALF),
    (TWO, "What was the second one again? Okay, book it", HALF), (TWO, "I don't mind, the first one is okay", NINE), (TWO, "What about the second one, that works for me", HALF),
    (TWO, "I thought about it, I'll take the second one", HALF), (THREE, "Not the first one. The third one is good", TEN), (TWO, "The second one tomorrow is fine", HALF),
    (TWO, "Please don't forget to book the second one", HALF), (TWO, "9:30 please, don't book 9", HALF), (TWO, "I can't come at 9 so the second one", HALF), (TWO, "not first, second", HALF),
    (TWO, "Can we do the second one?", HALF), (TWO, "I will come for the second one", HALF), (TWO, "Don't change it, the second one is fine", HALF)])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_a_clear_choice_is_prepared_at_once(phone, offer, words, meant, model):  # noqa: F811
    call = talk(phone, offer, book(model))
    says(call, KNEE, words)
    assert pending(call) == meant and not call.booked() and call.engine.generate.await_count <= 2


def test_that_one_after_two_times_is_asked_again(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    answer = says(call, KNEE, "Haan, that one.")[1]
    assert pending(call) is None and "9:00 AM" in answer and "9:30 AM" in answer


def test_a_repeated_time_is_then_that_one(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF), book(NINE))
    says(call, KNEE, "Can you remind me of the second time before I book?", "Okay, that one.")
    assert pending(call) == HALF


def test_a_time_that_is_gone_is_not_called_free(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    says(call, KNEE)
    call.docs.add("appointments", {"id": 900, "patient_id": "P9", "slot_id": HALF, "status": "confirmed", "version": 1})
    answer = says(call, "Can you tell me if I can book the second one?")[0]
    assert pending(call) is None and call.booked() == [HALF] and "9:30 AM is free" not in answer


def test_a_right_answer_of_the_model_is_not_turned_into_a_booking(phone):  # noqa: F811
    call = talk(phone, TWO, tell("Yes, the second one is 9:30 AM.", HALF), book(NINE))
    answer = says(call, KNEE, "Was it 9:30 for the second one?")[1]
    assert pending(call) is None and "9:30 AM" in answer


def test_a_single_offer_is_not_booked_against_their_word(phone):  # noqa: F811
    for words in ("Don't book it yet", "Before I book, what time was it?", "Don't book that, just repeat it"):
        call = talk(phone, ONE, book(HALF), book(HALF))
        says(call, KNEE, words)
        assert pending(call) is None and not call.booked() and not call.engine.awaiting, words
        says(call, "Okay, book it")
        assert pending(call) == HALF


def test_not_yet_also_holds_while_a_name_is_missing(phone):  # noqa: F811
    call = talk(phone, ONE, book(HALF), known=None)
    says(call, KNEE, "Yes")
    assert call.engine.awaiting == "name"
    says(call, "No, please don't book anything yet")
    assert pending(call) is None and not call.booked()


SECOND = "D06-20261230-1030"


@pytest.mark.parametrize("words", ASKING[:4] + ["I missed the second one, what time was it?", "Don't move it to the second one, just repeat it", "Can you tell me if I can take the second one?"])
def test_asking_never_moves_a_visit(phone, words):  # noqa: F811
    call = moving(phone, move(SECOND), move(SECOND))
    answer = says(call, words)[0]
    assert pending(call) is None and "10:30 AM" in answer and call.engine.offer.operation == "reschedule"
    assert sorted(call.booked()) == ["D05-20261224-0900", "D06-20261230-0900"]
    says(call, "The second one please")
    assert call.engine.snapshot()["pending"]["operation"] == "reschedule" and pending(call) == SECOND


@pytest.mark.parametrize("words", ["Don't move it yet", "Let me think about it once, I will tell you"])
def test_not_yet_never_moves_a_visit(phone, words):  # noqa: F811
    call = moving(phone, move(SECOND))
    says(call, words)
    assert pending(call) is None and "D06-20261230-0900" in call.booked()


def test_do_not_cancel_prepares_no_cancellation(phone):  # noqa: F811
    call = vikram(phone, ("get_patient_appointments", {"purpose": "cancel"}))
    says(call, "What time is my appointment?", "Vikram Kumar.", "Don't cancel it, I only wanted to know the time")
    assert pending(call) is None and call.engine.snapshot()["pending"] is None


def test_parking_between_the_offer_and_the_question(phone):  # noqa: F811
    call = talk(phone, TWO, PARKING, book(HALF), book(NINE))
    replies = says(call, KNEE, "Is there parking?", "Don't book yet, what was the second time?")
    assert "9:30 AM" in replies[2] and pending(call) is None and call.engine.offer.operation == "book"
    says(call, "The first one")
    assert pending(call) == NINE


@pytest.mark.parametrize("change", ["Actually it is for my mother", "With Dr Vikram, please", "No, I meant Saturday"])
def test_an_offer_for_somebody_or_something_else_is_over(phone, change):  # noqa: F811
    call = talk(phone, TWO, tell("Sure. What time would suit you?"), book(NINE))
    says(call, KNEE, change)
    engine = call.engine
    engine.planning, engine.planned_text = True, "Don't book it, what was the second time?"
    engine.wish = Wish()
    _, held = engine._meant(NINE)
    assert held and "9:30" not in held[1]


def test_two_doctors_at_one_time_need_the_name(phone):  # noqa: F811
    both = tell("Tomorrow at 11:00 AM I have Dr Meera Kulkarni, or Dr Vikram Balan at 11:00 AM. Who would you like?", ELEVEN, "D05-20261225-1100")
    call = talk(phone, both, book(ELEVEN))
    answer = says(call, "I have knee pain since two days, tomorrow what times do you have?", "The later one")[1]
    assert pending(call) is None and "Meera" in answer and "Vikram" in answer


# ------------------------------------------------------------ 2b. An offer that was not heard to its end

def cut_off(phone, words, *plans, offer=TWO, late=False):  # noqa: F811
    """The caller speaks while Mira is still offering. Returns the engine, its reply and the line."""
    async def call():
        line = spoken_line(phone, offer, *plans)
        await speak(line, KNEE)
        name = line.media.checkpoint
        await line.voice.speech_start()
        line.voice.input = None
        if late:
            line.talk.engine.played(line.voice.playback_id)
            await line.media.receive(line.voice, {"event": "playedStream", "streamId": "stream-1", "name": name or "1"})
        await speak(line, words, cut=True)
        said, engine = line.voice.last_turn.reply, line.talk.engine
        await line.voice.stop()
        return engine, said, line

    return asyncio.run(call())


@pytest.mark.parametrize("words", ["The second one", "The first one.", "The later one", "That one", "Yes, that one", "Take the second", "Haan, okay, book that", "Book that",
                                   "The second one tomorrow", "Book the second one with Dr Meera"])
def test_a_time_they_may_not_have_heard_is_asked_first(phone, words):  # noqa: F811
    engine, said, line = cut_off(phone, words, book(HALF))
    assert engine.snapshot()["pending"] is None and not line.talk.booked() and "?" in said and "AM" in said and engine.generate.await_count <= 2


@pytest.mark.parametrize("words", ["Book that", "Yes, that one", "take the first one"])
def test_one_time_they_may_not_have_heard_is_asked_first(phone, words):  # noqa: F811
    engine, said, line = cut_off(phone, words, book(HALF), offer=ONE)
    assert engine.snapshot()["pending"] is None and not line.talk.booked() and "9:30 AM" in said and "?" in said


@pytest.mark.parametrize("words, meant", [("Actually, I want tomorrow at 11 AM.", ELEVEN), ("9:30 is good for me", HALF)])
def test_a_time_they_say_themselves_needs_no_second_question(phone, words, meant):  # noqa: F811
    engine, _, line = cut_off(phone, words, book(meant))
    assert engine.snapshot()["pending"]["slot"]["id"] == meant and not line.talk.booked()


def test_a_late_message_does_not_make_the_offer_heard(phone):  # noqa: F811
    engine, said, _ = cut_off(phone, "The second one", book(HALF), late=True)
    assert engine.snapshot()["pending"] is None and "?" in said


@pytest.mark.parametrize("delivery", ["queued", "interrupted", "unknown", "completed"])
@pytest.mark.parametrize("words", ["The second one", "That second one is okay"])
def test_only_a_heard_offer_can_be_pointed_at(phone, delivery, words):  # noqa: F811
    call = talk(phone, TWO)
    says(call, KNEE)
    engine = call.engine
    engine.offer = replace(engine.offer, playback_id=4, delivery=delivery)
    engine.planning, engine.planned_text, engine.wish = True, words, Wish()
    meant, question = engine._meant(NINE)
    assert (meant == HALF and question is None) if delivery == "completed" else question


def test_the_answer_to_the_question_after_an_interruption_counts(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO, book(HALF), book(HALF))
        line.speech.go.set()
        await speak(line, KNEE)
        await line.voice.speech_start()
        line.voice.input = None
        await speak(line, "The second one", cut=True)
        await played(line)
        line.voice.input = None
        await speak(line, "The second one")
        waiting = line.talk.engine.snapshot()["pending"]
        await line.voice.stop()
        return waiting

    assert asyncio.run(call())["slot"]["id"] == HALF


def test_a_heard_offer_and_a_cut_readback(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO, book(HALF))
        line.speech.go.set()
        await speak(line, KNEE)
        await played(line)
        line.voice.input = None
        await speak(line, "The second one")
        assert line.talk.engine.snapshot()["pending"]["slot"]["id"] == HALF
        await line.voice.speech_start()
        line.voice.input = None
        await speak(line, "Yes", cut=True)
        await line.voice.stop()
        return line.talk.booked()

    assert asyncio.run(call()) == []


# ------------------------------------------------------------ 3. Notes for the voice, and words

BROKEN = ["[softly].", "[softly] ...", "[softly],", "[softly", "[[softly]]", "[softly] {gentle concern}.", "{gentle concern", "[ ]", "{}", "...", "!!!", " , . ", "   ",
          "[amused] [softly] ...", "[gentle concern]\n.", "{amused},", "softly]", "[[softly] ...", "\u200b", "[softly]\x00", "—", "[{softly}]!"]


@pytest.mark.parametrize("raw", BROKEN)
def test_a_reply_without_words_is_never_spoken(phone, raw):  # noqa: F811
    assert split_notes(raw)[0] == ""
    call = talk(phone, known=None)
    bodies = connected(call.engine, reply(raw, "gentle concern"))
    history = list(call.engine.state.history)
    answer = says(call, "My back is hurting.")[0]
    assert answer == MISSED and len(bodies) == 1 and call.log[-1][2] == "model_retry" and not call.engine.feeling
    assert pending(call) is None and not call.booked() and call.engine.state.history == history


@pytest.mark.parametrize("raw", ["[softly].", "[softly", "[[softly]]", "..."])
@pytest.mark.parametrize("failing", [False, True])
def test_what_the_voices_get_after_a_broken_note(phone, raw, failing):  # noqa: F811
    async def work(line):
        connected(line.talk.engine, reply(raw, "gentle concern"))
        await speak(line, "My back is hurting.")
        await line.voice.stream_task

    inputs, said, _ = performed(phone, work, failing=failing)
    words = said if failing else [text.removeprefix("[Indian accent, normal phone call] ") for text in inputs]
    assert len(words) == 1 and "missed that" in words[0] and not any(mark in words[0] for mark in "[]{}")


@pytest.mark.parametrize("raw, words, note", [
    ("[softly] How long has it been hurting?", "How long has it been hurting?", "softly"), ("{gentle concern} When did it start?", "When did it start?", "gentle concern"),
    ("[softly] ... When did it start?", "When did it start?", "softly"), ("How long has it been hurting? [gently]", "How long has it been hurting?", "gently"),
    ("[softly] [concerned] Can you come tomorrow?", "Can you come tomorrow?", "softly"), ("How long has it been hurting [gently]?", "How long has it been hurting?", "gently"),
    ("How long has it been hurting? [gently", "How long has it been hurting?", ""), ("[[softly]] When did it start?", "When did it start?", "softly"),
    ("Is [9:30 AM] okay?", "Is 9:30 AM okay?", ""), ("9:30 AM.", "9:30 AM.", ""), ("Yes.", "Yes.", ""), ("No.", "No.", ""), ("Dr Rao.", "Dr Rao.", ""), ("Tomorrow.", "Tomorrow.", ""),
    ("Monday?", "Monday?", ""), ("Sure.", "Sure.", ""), ("Eleven thirty.", "Eleven thirty.", ""), ("Oh... since when?", "Oh... since when?", ""), ("हाँ.", "हाँ.", "")])
def test_words_stay_as_they_are(raw, words, note):
    assert split_notes(raw) == (words, note)


@pytest.mark.parametrize("raw", ["[softly How long has it been hurting?", "I can see you have [pain at 10"])
def test_nobody_guesses_where_a_broken_note_ends(raw):
    words, _ = split_notes(raw)
    assert "softly" not in words and "[" not in words


def test_long_broken_text_costs_nothing():
    from time import perf_counter
    start = perf_counter()
    for text in ("[" * 400, "[a" * 200, "{[" * 200, "[a] " * 100, "[a]." * 100, "." * 400, " ." * 200):
        assert "[" not in split_notes(text)[0]
    assert perf_counter() - start < .25


def test_a_short_answer_is_an_answer(phone):  # noqa: F811
    for text in ("Yes.", "No.", "That's 9:30 AM."):
        call = talk(phone, TWO, feels(text, "warm and clear"))
        call.engine.ask_when = False
        says(call, KNEE)
        answer = says(call, "So the morning, right?")[0]
        assert text.rstrip(".") in answer and call.log[-1][2] == "reply" and call.engine.feeling == "warm and clear"


def test_the_feeling_of_an_older_reply_is_gone(phone):  # noqa: F811
    async def work(line):
        for words in (COLD, "For three days, and I feel so weak.", "It is really bad since three days."):
            await speak(line, words)
            await played(line)
            line.voice.input = None

    inputs, _, line = performed(phone, work, JOKE, feels("[softly] ...", "amused"), SAD)
    assert [text.split("] ")[0] for text in inputs] == ["[Indian accent, normal phone call, amused", "[Indian accent, normal phone call", "[Indian accent, normal phone call, gentle concern"]
    assert "missed that" in inputs[1] and line.talk.engine.failures == 0


def test_two_broken_replies_hand_over(phone):  # noqa: F811
    call = talk(phone, known=None)
    bodies = connected(call.engine, reply("[softly"), reply("..."))
    says(call, "My back is hurting.", "My back is hurting a lot.")
    assert [row[2] for row in call.log] == ["model_retry", "provider_recovery"] and len(bodies) == 2


def test_a_broken_reply_beside_a_real_tool(phone):  # noqa: F811
    call = talk(phone)
    call.engine.generate.side_effect = [function_reply(("find_appointments", {"department_id": "orthopaedics", "date": "2026-12-25"}), feels("[softly] ...", "sad"))]
    answer = says(call, "I have knee pain since two days, any time tomorrow")[0]
    assert "..." not in answer and "Dr" in answer and MISSED not in answer and not call.engine.feeling


def test_no_voice_ever_gets_a_reply_without_words(phone):  # noqa: F811
    from app.services.mira_gemini import MiraTurn

    async def work(line):
        await line.voice._speak(MiraTurn(" ... ", "reply", feeling="amused"), 0.0)
        await line.voice.stream_task

    inputs, _, _ = performed(phone, work)
    assert len(inputs) == 1 and "missed that" in inputs[0] and "amused" not in inputs[0]


def test_a_plain_answer_gets_no_feeling(phone):  # noqa: F811
    async def work(line):
        await speak(line, "My back is hurting.")
        await line.voice.stream_task

    assert performed(phone, work, feels("Since when?", ""))[0] == ["[Indian accent, normal phone call] I'm sorry to hear that. Since when?"]


# ------------------------------------------------------------ From the caller to the voice

def test_a_worried_caller_from_end_to_end(phone):  # noqa: F811
    bodies = []

    async def work(line):
        bodies.extend([connected(line.talk.engine, reply("That sounds uncomfortable. How long has your back been hurting?", "gentle concern"))])
        await speak(line, "My back pain became much worse at 12:30 AM.")
        await line.voice.stream_task

    for failing in (False, True):
        bodies.clear()
        inputs, said, line = performed(phone, work, failing=failing)
        engine, (body,) = line.talk.engine, bodies[0]
        system = instruction(body)
        assert system.startswith(PHONE_PROMPT) and "AM means" not in system and body["contents"][-1]["parts"][0]["text"] == "My back pain became much worse at 12:30 AM"
        assert hours(engine.asked) == NO_HOURS and engine.feeling == "gentle concern"
        words = "That sounds uncomfortable. How long has your back been hurting?"
        assert line.voice.last_turn.reply == words
        assert said == [words] if failing else inputs == [f"[Indian accent, normal phone call, gentle concern] {words}"]


def test_a_whole_booking_needs_no_extra_turn(phone):  # noqa: F811
    call = talk(phone, tell("Oh, your knee. How long has it been hurting?"), TWO, book(HALF))
    says(call, "My knee pain got worse at 12:30 AM.", "For two days. Tomorrow morning is fine.", "The second one works for me", "Yes")
    assert call.booked() == [HALF] and call.engine.generate.await_count == 3


def test_a_whole_move_changes_only_that_visit(phone):  # noqa: F811
    call = moving(phone, move(SECOND), move(SECOND))
    says(call, "Don't move it yet, what was the second time?", "Okay, the second one", "Yes")
    assert sorted(call.booked()) == ["D05-20261224-0900", SECOND]
