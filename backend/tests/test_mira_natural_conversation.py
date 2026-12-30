"""Which time a caller means, what Mira asked, and what they really heard. Then: her words stay short, and nothing waits longer.

The model is scripted here. These tests prove what the application does with an answer, and not how the real model talks.
"""

import asyncio

import pytest

from app.api.mira_phone import PhoneMedia
from app.services.mira_gemini import function_reply
from app.voice.mira_delivery import as_spoken
from app.voice.mira_dialogue import pointed_at, spoken_order
from app.voice.mira_phone_identity import ASKED, RANGE_QUESTION, WHICH_SUITS
from app.voice.mira_voice import VoiceEvent
from test_mira_hello import new_caller
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import Line
from test_mira_whole_calls import Talk, book, fill, find, says, tell

NINE, HALF, TEN = "D06-20261225-0900", "D06-20261225-0930", "D06-20261225-1000"
KNEE = "I have knee pain since two days, tomorrow morning is fine"
TWO = tell("Dr Meera Kulkarni is free tomorrow at 9:00 AM and 9:30 AM. Which is better?", NINE, HALF)
TURNED = tell("Dr Meera Kulkarni is free tomorrow at 9:30 AM or 9:00 AM. Which is better?", HALF, NINE)
ONE = tell("Dr Meera Kulkarni is free tomorrow at 9:30 AM. Would that work?", HALF)
PARKING = tell("Sorry, I don't know about parking.")


def talk(phone, *plans, known="Kisho"):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    call = Talk(repo, docs, *plans)
    call.engine.quick = call.engine.ask_when = call.engine.ask_reason = True
    return call


def pending(call):
    waiting = call.engine.snapshot()["pending"]
    return waiting["slot"]["id"] if waiting else None


def slot(identifier, doctor="Dr Meera Kulkarni"):
    day, clock = identifier.split("-")[1:]
    return {"id": identifier, "doctor": doctor, "doctor_id": identifier[:3], "starts_at": f"{day[:4]}-{day[4:6]}-{day[6:]}T{clock[:2]}:{clock[2:]}:00+05:30"}


# ------------------------------------------------------------ Which one they mean

@pytest.mark.parametrize("words", ["Haan, that one", "Ya okay okay", "Yes yes book it", "That is fine for me", "Okay please confirm", "Same one only"])
@pytest.mark.parametrize("chosen", [NINE, HALF])
def test_two_times_and_a_plain_yes_need_one_short_question(phone, words, chosen):  # noqa: F811
    call = talk(phone, TWO, book(chosen))
    reply = says(call, KNEE, words)[1]
    assert "9:00 AM" in reply and "9:30 AM" in reply and reply.count("?") == 1 and not pending(call) and not call.booked()


@pytest.mark.parametrize("words", ["Haan, that one", "Yes that one is okay", "Okay book it"])
def test_the_same_words_after_one_time_prepare_exactly_that(phone, words):  # noqa: F811
    call = talk(phone, ONE, book(HALF))
    reply = says(call, KNEE, words)[1]
    assert pending(call) == HALF and "name" not in reply.lower() and not call.booked()


@pytest.mark.parametrize("offer, words, meant", [
    (TWO, "The later one", HALF), (TWO, "the earlier one is good", NINE), (TWO, "I'll take the second one", HALF), (TWO, "First one please", NINE), (TWO, "second", HALF),
    (TWO, "the last one", HALF), (TURNED, "The first one", HALF), (TURNED, "the second slot", NINE), (TURNED, "the later one", HALF), (TURNED, "earlier one", NINE),
])
@pytest.mark.parametrize("model", [NINE, HALF])
def test_the_spoken_order_decides_and_not_the_model(phone, offer, words, meant, model):  # noqa: F811
    call = talk(phone, offer, PARKING, book(model))
    says(call, KNEE, "Is there parking?", words)
    assert pending(call) == meant and call.engine.generate.await_count == 3 and not call.booked()


def test_the_question_about_a_time_chooses_nothing(phone):  # noqa: F811
    for answer in (tell("The second one is 9:30 AM."), tell("The second one is 9:30 AM. Would that work?"), book(HALF)):
        call = talk(phone, TWO, answer, book(HALF))
        replies = says(call, KNEE, "What was the second time?", "The first one then")
        assert "9:30 AM" in replies[1] and not call.log[1][2] == "prepare_booking"
        assert "9:00 AM" in replies[2] or answer[0] == "reply" and "Would that" in answer[1]["text"], call.log


def test_after_hearing_one_time_again_that_one_is_clear(phone):  # noqa: F811
    call = talk(phone, TWO, tell("The second one is 9:30 AM."), book(HALF))
    says(call, KNEE, "What was the second time?", "Okay, that one")
    assert pending(call) == HALF


def test_the_same_unclear_answer_twice_gets_an_easier_question(phone):  # noqa: F811
    call = talk(phone, TWO, book(NINE), book(NINE))
    replies = says(call, KNEE, "Haan, that one", "Haan haan, okay")
    assert replies[1] != replies[2] and replies[2] == "Is 9:00 AM okay?" and not pending(call)
    says(call, "Yes")
    assert pending(call) == NINE and call.engine.generate.await_count == 3


def test_two_doctors_at_the_same_time_are_told_apart_by_name(phone):  # noqa: F811
    both = tell("Tomorrow at 11:00 AM I have Dr Meera Kulkarni, or Dr Vikram Balan at 11:00 AM. Who would you like?", "D06-20261225-1100", "D05-20261225-1100")
    call = talk(phone, both, book("D06-20261225-1100"), book("D06-20261225-1100"))
    call.engine.asked = call.engine.asked
    first, second = says(call, "I have knee pain since two days, tomorrow what times do you have?", "The later one")
    assert "Meera" in second and "Vikram" in second and not pending(call), first
    says(call, "The second one")
    assert pending(call) == "D05-20261225-1100"


def test_a_chosen_time_that_is_gone_is_never_swapped_for_the_other(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    says(call, KNEE)
    call.docs.rows_by_name["appointments"].append({"id": 900, "patient_id": "P9", "slot_id": HALF, "status": "confirmed", "version": 1})
    reply = says(call, "The second one")[0]
    assert "just taken" in reply and "?" in reply and not pending(call) and call.booked() == [HALF]  # Only the other patient's booking.


@pytest.mark.parametrize("change", ["Actually it is for my mother", "I want to see Dr Vikram", "No, I meant Saturday"])
def test_an_old_offer_does_not_survive_a_change(phone, change):  # noqa: F811
    call = talk(phone, TWO, tell("Sure. What time would suit you?"), book(NINE))
    says(call, KNEE, change)
    call.engine.planning, call.engine.planned_text = True, "that one"
    changed = call.engine.offer is None or change.startswith("Actually") and call.engine.for_someone_else
    assert changed or call.engine._meant(NINE)[1]  # Either nothing is on offer, or they are asked again.


@pytest.mark.parametrize("words, index", [
    ("the first one", 0), ("second slot please", 1), ("option two", 1), ("number one", 0), ("the last one", 1), ("the later time", 1), ("yes the second", 1), ("the third one", None),
])
def test_pointing_words(words, index):
    slots = (slot(NINE), slot(HALF))
    assert pointed_at(words, slots) == ([slots[index]] if index is not None else list(slots))


@pytest.mark.parametrize("words", ["any earlier time", "do you have a later one", "this is my first time", "the last time i came it was good", "not the first one", "the first or the second one",
                                   "on the second", "in one second", "first tell me the doctor", "i can come later", "no other than the second one"])
def test_words_that_point_at_nothing(words):
    assert pointed_at(words, (slot(NINE), slot(HALF))) is None


def test_the_order_is_read_from_the_sentence():
    slots = [slot(NINE), slot(HALF), slot("D05-20261225-0930", "Dr Vikram Balan")]
    assert [row["id"] for row in spoken_order("Dr Meera Kulkarni is free at 9:30 AM or 9:00 AM.", slots[:2])] == [HALF, NINE]
    assert [row["id"] for row in spoken_order("At 9:30 AM, Dr Vikram Balan or Dr Meera Kulkarni?", slots[1:])] == ["D05-20261225-0930", HALF]
    assert spoken_order("What day would you like?", slots) == [] and spoken_order("At 9 AM", slots[:1]) == slots[:1] and not spoken_order("At 9:30 AM", slots[:1])


# ------------------------------------------------------------ What was asked, whatever the words

WRITTEN = {"What health problem are you having?": {"reason"}, "How long has it been hurting?": {"how_long"}, "What day and time would you like to come?": {"when"},
           "Dr Dev Malhotra is free at 9:00 AM. Would you like to see Dr Dev Malhotra instead?": {"other_doctor"}, "Dr Dev is free at 9:00 AM. " + RANGE_QUESTION[1]: {"when"},
           "Would you like to see the doctor?": set(), "Is there anything else I can help with?": set(), "Dr Dev is free at 9:00 AM and 9:30 AM. " + WHICH_SUITS: set()}


@pytest.mark.parametrize("written, kinds", WRITTEN.items())
def test_what_was_asked_is_the_same_by_note_and_by_words_and_survives_new_words(phone, written, kinds):  # noqa: F811
    from app.services.mira_gemini import MiraTurn
    engine = new_caller(phone).engine
    engine.last_reply = written
    by_words = {kind for kind in ASKED if engine._asked(kind)}
    engine._note(turn := MiraTurn(written, "reply"))
    engine.last_reply = turn.reply
    by_note = {kind for kind in ASKED if engine._asked(kind)}
    engine.speaking(turn.reply, "Completely different words.", 7)
    assert by_words == by_note == kinds == {kind for kind in ASKED if engine._asked(kind)}
    engine.last_reply = "Which day suits you?"  # Set by another path: her words are read, as before.
    assert engine._asked("when") and not engine._asked("reason")


# ------------------------------------------------------------ What reached the caller

class Speech:
    def __init__(self):
        self.go, self.asked, self.closed = asyncio.Event(), [], 0

    async def stream(self, text):
        self.asked.append(text)
        try:
            yield b"\x70\x17" * 1600
            await self.go.wait()
            yield b"\x70\x17" * 1600
        finally:
            self.closed += 1


class Wire:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)

    def count(self, event):
        return sum(message["event"] == event for message in self.sent)


def spoken_line(phone, *plans):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    line = Line(repo, docs, [], [], *plans)
    line.speech, line.wire = Speech(), Wire()
    line.media = PhoneMedia(line.wire, "stream-1")
    line.voice.tts, line.voice.emit = line.speech, line.media.emit
    return line


async def speak(line, words, **turn):
    line.talk.engine.barged_in = turn.get("cut", False)
    reply = line.talk.engine.identity_turn(words, True) or await line.talk.engine.respond(words)
    await line.voice._speak(reply, 0.0)
    for _ in range(6):
        await asyncio.sleep(0)


async def played(line, name=None):
    await line.voice.stream_task
    await line.media.receive(line.voice, {"event": "playedStream", "streamId": "stream-1", "name": name or line.media.checkpoint})
    line.voice._stop_waiting()


def test_the_first_sound_goes_out_before_the_rest_exists(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO)
        await speak(line, KNEE)
        assert line.wire.count("playAudio") == 1 and line.wire.count("checkpoint") == 0 and not line.speech.go.is_set()
        line.speech.go.set()
        await line.voice.stream_task
        assert line.wire.count("playAudio") == 2 and line.wire.count("checkpoint") == 1
        await line.voice.stop()

    asyncio.run(call())


def test_an_interruption_stops_the_rest_of_the_sound(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO)
        await speak(line, KNEE)
        await line.voice.speech_start()
        line.speech.go.set()
        for _ in range(6):
            await asyncio.sleep(0)
        assert line.wire.count("playAudio") == 1 and line.wire.count("clearAudio") == 1 and line.wire.count("checkpoint") == 0 and line.speech.closed == 1
        await line.voice.stop()

    asyncio.run(call())


def test_an_offer_counts_as_heard_only_after_its_own_checkpoint(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO)
        engine = line.talk.engine
        line.speech.go.set()
        await speak(line, KNEE)
        assert engine.offer.delivery == "queued" and engine.offer.playback_id == line.voice.playback_id
        await line.voice.stream_task
        await played(line, "mira-999")
        engine.played(engine.offer.playback_id - 1)
        assert engine.offer.delivery == "queued"
        await line.voice.on_playback(VoiceEvent(event="playback_finished", playback_id=line.voice.playback_id - 1, audio_kind="live_pcm"))
        assert engine.offer.delivery == "queued"
        await played(line)
        assert engine.offer.delivery == "completed"
        engine.barged_in = False
        engine.identity_turn("Is there parking?", True)
        assert engine.said_slots == {NINE, HALF}
        await line.voice.stop()

    asyncio.run(call())


def test_a_cut_offer_is_not_heard_and_keeps_both_times(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, TWO, tell("Dr Meera Kulkarni is free tomorrow at 9:30 AM. Would that work?", HALF))
        engine = line.talk.engine
        await speak(line, KNEE)
        await line.voice.speech_start()
        line.voice.input = None
        await speak(line, "Any other time?", cut=True)
        assert not engine.said_slots and "9:30 AM" in engine.last_reply  # It may be exactly the one that they missed.
        await line.voice.stop()

    asyncio.run(call())


def test_a_readback_that_was_cut_gives_no_consent(phone):  # noqa: F811
    async def call():
        line = spoken_line(phone, ONE)
        line.speech.go.set()
        await speak(line, KNEE)
        await played(line)
        line.speech.go.clear()
        await speak(line, "Yes")
        waiting = line.talk.engine.snapshot()["pending"]
        await line.voice.speech_start()  # "Mhm" in the middle of the readback.
        line.voice.input = None
        await played_late(line, waiting)
        again = line.talk.engine.snapshot()["pending"]
        assert not again["acknowledged"] and line.talk.engine.heard_readback is None
        await speak(line, "Yes", cut=True)
        assert not line.talk.booked()
        await line.voice.stop()

    async def played_late(line, waiting):
        for event in ("playback_started", "playback_voiced", "playback_finished"):
            await line.voice.event(VoiceEvent(event=event, playback_id=line.voice.playback_id, audio_kind="live_pcm"))

    asyncio.run(call())


# ------------------------------------------------------------ Corrections and details

@pytest.mark.parametrize("answer, after", [("For three days. Tomorrow after eleven.", 660), ("Three days, tomorrow after 11 AM", 660), ("Since Monday. Friday after 11 AM.", 660),
                                           ("From yesterday evening", None), ("Since Monday", None), ("Saturday I fell down", None), ("From Monday. It started on Sunday evening.", None)])
def test_how_long_and_when_can_come_in_one_answer(phone, answer, after):  # noqa: F811
    call = talk(phone, tell("Oh. How long has it been hurting?"), tell("Okay."))
    says(call, "My knee is paining", answer)
    assert call.engine.asked.after == after and bool(call.engine.asked.days) == (after is not None)


def test_a_new_doctor_after_no_is_the_one_they_get(phone):  # noqa: F811
    call = talk(phone, TWO, find("2026-12-25"))
    assert "Vikram" in says(call, KNEE, "No no, with Dr Vikram")[1]
    call = talk(phone, TWO, find("2026-12-25"))
    says(call, KNEE, "No, not Dr Vikram")
    assert call.engine.talk_doctor == "D06"


def test_yes_but_make_it_eleven_needs_a_new_yes(phone):  # noqa: F811
    call = talk(phone, ONE, book("D06-20261225-1100"))
    says(call, KNEE, "Yes")
    assert pending(call) == HALF
    says(call, "Yes, but make it eleven.")
    assert pending(call) == "D06-20261225-1100" and not call.booked()
    says(call, "Yes")
    assert call.booked() == ["D06-20261225-1100"]


@pytest.mark.parametrize("words", ["I'm stuck at work. Can I come late?", "Traffic is bad, I may be late", "I'm very busy at the office today"])
def test_being_late_or_busy_moves_nothing(phone, words):  # noqa: F811
    call = talk(phone, tell("I don't know the rule for coming late, sorry."), known="Kisho Kumar")
    call.docs.rows_by_name["appointments"].append({"id": 1, "patient_id": "P1", "slot_id": "D05-20261230-1100", "status": "confirmed", "version": 1})
    says(call, words)
    assert not call.engine.rescheduling and not pending(call) and call.booked() == ["D05-20261230-1100"]


# ------------------------------------------------------------ Her words

def test_short_lines_without_a_routine_opening(phone):  # noqa: F811
    assert as_spoken(says(talk(phone), "I need an appointment.")[0]) == "What seems to be the problem?"
    call = talk(phone, TWO, find("2026-12-25"))
    says(call, KNEE)
    reply = asyncio.run(call.say("No no, with Dr Vikram", interrupts=True))
    assert not reply.startswith("I understand")


def test_which_one_suits_you_is_said_once(phone):  # noqa: F811
    call = talk(phone, find("2026-12-25"), find("2026-12-26"))
    call.engine.when_asked = True
    first, second = says(call, "I have knee pain since two days, tomorrow please", "And on Saturday?")
    assert (WHICH_SUITS in first) + (WHICH_SUITS in second) <= 1


def test_an_honest_answer_to_a_question_can_end_there(phone):  # noqa: F811
    reply = says(talk(phone, tell("I don't have the payment rules here, sorry. The hospital desk can tell you.")), "My niece is paying. Is that okay?")[0]
    assert "knee" not in reply and "?" not in reply
    assert "?" in says(talk(phone, tell("Sure. Dr Meera Kulkarni is free tomorrow at 3:00 AM.")), "Can I come tomorrow?")[0]  # Never only "Sure.".


def test_two_tools_at_once_ask_one_question(phone):  # noqa: F811
    call = talk(phone)
    call.engine.generate.side_effect = [function_reply(tell("Dr Meera can see you tomorrow. Shall I look?"), find("2026-12-25"))]
    call.engine.when_asked = True
    assert says(call, KNEE)[0].count("?") == 1


def test_the_model_learns_what_was_really_said(phone):  # noqa: F811
    call = talk(phone, tell("Hello, this is Apollo Hospital. How can I help you today?"))
    reply = says(call, "Hi, can you tell me something?")[0]
    answer = call.engine.state.history[-1][-1].parts[0].function_response.response
    assert answer["spoken"] == reply and "Kisho" not in str(answer)


# The evaluation with the real Gemini on 30 December 2026: mistakes that the application made or let through.

ELEVEN = "That's alright. Tomorrow at 11:00 AM we have {} in general medicine or Dr Vikram Balan in orthopaedics. Which would you prefer?"


@pytest.mark.parametrize(("written", "said"), [("Dr Nisha Malhotra", "Dr Nisha Krishnan"), ("Dr Nisha Krishnan", "Dr Nisha Krishnan"), ("Dr Nisha", "Dr Nisha")])
def test_two_doctors_never_become_one_name(phone, written, said):  # noqa: F811
    call = talk(phone, tell(ELEVEN.format(written), "D11-20261225-1100", "D05-20261225-1100"))
    reply = asyncio.run(call.say("I need to see a doctor, but I don't want to say why. Tomorrow, eleven o'clock."))
    assert f"{said} in" in reply and "Malhotra" not in reply


def test_the_time_the_model_understood_survives_a_change_of_doctor(phone):  # noqa: F811
    call = talk(phone, tell("Dr Dev Malhotra in general medicine can see you. When would you like to come?"),
                tell("Dr Nisha Krishnan in general medicine is available at 1:30 PM on Saturday. Would that work?", "D11-20261226-1330"))
    assert "1:30 PM" in says(call, "I have stomach pain since yesterday", "No no, not morning. The latest you have on Saturday.")[-1]


def test_an_honest_answer_is_kept_when_the_offer_is_replaced(phone):  # noqa: F811
    call = talk(phone, tell("We can book an orthopaedics visit for your knee. What day and time work for you?"),
                tell("I don't have the fee details. For tomorrow morning, we have Dr Meera Kulkarni in Orthopaedics with slots open at 9:00 AM and 9:30 AM.",
                     "D06-20261225-0900", "D06-20261225-0930"))
    reply = says(call, "I have knee pain since three days.", "Tomorrow morning. And how much is the consultation fee?")[-1]
    assert reply.startswith("I don't have the fee details.") and "9:00 AM" in reply and reply.count("I don't have") == 1


def test_the_feeling_stays_with_her_own_words_and_never_moves_to_the_application(phone):  # noqa: F811
    def feeling(text, *slots, words="I have knee pain since three days"):
        call = talk(phone, ("reply", {"text": text, "offered_slot_ids": list(slots), "feeling": "calm"}))
        reply = asyncio.run(call.say(words))
        return reply, call.engine.feeling
    reply, note = feeling("That sounds painful. Dr Meera Kulkarni in orthopaedics is free tomorrow at 9:00 AM. Would that work?", "D06-20261225-0900")
    assert "That sounds painful." in reply and "9:00 AM" not in reply and note == "calm"  # She asks when first. Her own sentence stays.
    reply, note = feeling("Dr Meera Kulkarni is free tomorrow at 9:00 AM. Would that work?", "D06-20261225-0900")
    assert "Would that work" not in reply and note == ""
