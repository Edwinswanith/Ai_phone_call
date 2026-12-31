"""The call of 30 December 2026, 17:51. The booking was right, but it took five minutes: a severe headache without a question about danger signs, a
specialist before the general doctor, a doctor's name that did not count as an answer, and the same long question five times."""

import pytest

from app.services.mira_safety import HEADACHE_CHECK, SEVERE_HEADACHE
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import book, says, tell

NEURO, NEURO_LATER, DEV, DEV_LATER, NISHA = "D07-20261225-1000", "D07-20261225-1030", "D12-20261225-0930", "D12-20261225-0900", "D11-20261225-1100"
TWO = tell("Dr Nisha Krishnan has 11:00 AM, or Dr Dev Malhotra has 9:30 AM tomorrow. Which one?", NISHA, DEV)


def call(phone, *plans):  # noqa: F811
    talk = quick(phone, *plans)
    talk.engine.name, talk.engine.when_asked, talk.engine.reason_asked, talk.engine.ask_reason = "Edwin", True, True, False
    return talk


def pending(talk):
    waiting = talk.engine.snapshot()["pending"]
    return waiting["slot"]["id"] if waiting else None


# ------------------------------------------------------------ Danger signs

@pytest.mark.parametrize("words", [
    "But my headache is very severe. Can you allocate me some other slots?", "I have a severe headache", "It's the worst headache of my life", "My head is paining very badly",
    "I got a sudden headache", "unbearable head pain since morning", "The migraine is really bad"])
def test_a_severe_headache_gets_one_question_about_danger_signs(phone, words):  # noqa: F811
    talk = call(phone, tell("Tell me more."), tell("Tell me more."))
    replies = says(talk, words, "No", words)
    assert replies[0] == HEADACHE_CHECK and "1 1 2" in replies[0] and replies[2] != HEADACHE_CHECK
    assert talk.log[1][2] not in {"phone_emergency", "phone_handoff"}


@pytest.mark.parametrize("words", ["I have a headache", "The headache is not severe", "It's not a very bad headache", "I had a severe headache last year", "The traffic was very bad",
                                   "I have severe back pain"])
def test_an_ordinary_headache_does_not(words):
    assert not SEVERE_HEADACHE.search(words)


@pytest.mark.parametrize("answer", ["Yes", "Yeah, I can't see properly", "No, but my left hand is numb", "I fainted this morning", "my vision is blurred"])
def test_a_danger_sign_is_an_emergency(phone, answer):  # noqa: F811
    talk = call(phone)
    says(talk, "I have a very severe headache", answer)
    assert talk.log[-1][2] == "phone_emergency" and "1 1 2" in talk.log[-1][1]


@pytest.mark.parametrize("answer", ["No", "No, nothing.", "No fainting, no weakness", "Not at all"])
def test_no_refuses_none_of_the_times_on_offer(phone, answer):  # noqa: F811
    talk = call(phone, tell("Dr Dev Malhotra is free tomorrow at 9:30 AM. Would that work?", DEV), tell("Shall we keep 9:30 AM tomorrow with Dr Dev Malhotra?", DEV), book(DEV))
    replies = says(talk, "I want to see a doctor tomorrow at 9:30, I have a headache", "My headache is very severe", answer)
    assert replies[1] == HEADACHE_CHECK and "leave those times" not in replies[2] and "9:30 AM" in replies[2]
    assert DEV not in talk.engine.refused_slots


def test_a_no_that_goes_on_keeps_the_rest(phone):  # noqa: F811
    talk = call(phone, tell("Dr Dev Malhotra is free tomorrow at 9:30 AM. Would that work?", DEV))
    says(talk, "My headache is very severe", "No. Can I get 9:30 tomorrow?")
    assert talk.engine.planned_text == "Can I get 9:30 tomorrow?"


def test_the_name_that_mira_still_waits_for_is_asked_again(phone):  # noqa: F811
    talk = call(phone)
    talk.engine.name, talk.engine.known = None, None
    talk.engine.action, talk.engine.awaiting = ("prepare_booking", {"slot_id": DEV}), "name"
    replies = says(talk, "My headache is very severe", "No")
    assert replies[0] == HEADACHE_CHECK and replies[1].startswith("Okay.") and "name" in replies[1] and talk.engine.awaiting == "name"


def test_what_did_you_say_keeps_the_question_open(phone):  # noqa: F811
    talk = call(phone)
    replies = says(talk, "I have a severe headache", "Sorry, what did you say?", "Yes")
    assert replies[1] == HEADACHE_CHECK and talk.log[-1][2] == "phone_emergency"


# ------------------------------------------------------------ The general doctor first

def test_a_headache_goes_to_the_general_doctor_also_at_an_impossible_hour(phone):  # noqa: F811
    talk = call(phone, tell("We don't have night appointments. Dr Aditi Narang in neurology is available tomorrow at 10:00 AM and 10:30 AM. Would either work?", NEURO, NEURO_LATER))
    reply = says(talk, "So I want to book an appointment tomorrow at 11PM. I have been having headaches for the past seven days. And")[0]
    assert "General Medicine" in reply and "Aditi" not in reply and "11:00 PM isn't possible" in reply and "tomorrow at 9:00 AM" in reply


def test_a_migraine_or_a_named_specialist_stays_as_it_is(phone):  # noqa: F811
    talk = call(phone, tell("Dr Aditi Narang in neurology is free tomorrow at 10:00 AM. Would that work?", NEURO))
    assert "Aditi" in says(talk, "I get migraine headaches, tomorrow at 10 please")[0]


# ------------------------------------------------------------ A name is an answer

@pytest.mark.parametrize("words", ["Doctor Dev Malhotra.", "And Malhotra.", "Doctor Dev Malhotra. Right?", "Then Malhotra would be the right fit. Right?", "Can you book in slot for Dev Malhotra?"])
@pytest.mark.parametrize("cut", [True, False])
def test_the_doctors_name_chooses_also_after_an_interruption(phone, words, cut):  # noqa: F811
    talk = call(phone, TWO, book(DEV))
    says(talk, "Fever since two days, any time tomorrow")
    engine = talk.engine
    engine.speaking(engine.last_reply, engine.last_reply, 5)
    engine.interrupted(5) if cut else engine.played(5)

    import asyncio
    reply = asyncio.run(talk.say(words, interrupts=cut))
    assert pending(talk) == DEV and "Dev Malhotra" in reply and "Nisha" not in reply and not talk.booked()


@pytest.mark.parametrize("words", ["Don't book Dr Dev Malhotra", "I'll think about Dr Dev Malhotra and call you back"])
def test_a_name_in_a_refusal_chooses_nothing(phone, words):  # noqa: F811
    talk = call(phone, TWO, book(DEV))
    says(talk, "Fever since two days, any time tomorrow", words)
    assert pending(talk) is None and not talk.booked()


def test_a_doctor_nobody_named_is_not_on_offer(phone):  # noqa: F811
    skin = "D06-20261225-0930"
    talk = call(phone, tell("Dr Dev Malhotra in general medicine has 9:30 AM tomorrow. Would you like that?", skin, DEV), book(DEV))
    says(talk, "Fever since two days, any time tomorrow")
    assert [slot["id"] for slot in talk.engine.offer.slots] == [DEV]
    says(talk, "Yeah, I would love that")
    assert pending(talk) == DEV


# ------------------------------------------------------------ The final question

def test_after_an_interruption_the_final_question_is_short_and_a_yes_must_still_follow_it(phone):  # noqa: F811
    import asyncio
    talk = call(phone, tell("Dr Dev Malhotra is free tomorrow at 9:30 AM. Would that work?", DEV), book(DEV))
    says(talk, "Fever since two days, tomorrow 9:30")

    async def end():
        first = await talk.say("Okay, please book it", heard=False)
        second = await talk.say("Yes. Yes.", heard=False, interrupts=True)
        assert not talk.booked()  # They had not heard the question to its end.
        third = await talk.say("", heard=True, interrupts=True)
        assert not talk.booked()
        return first, second, third, await talk.say("Yes")
    first, second, third, done = asyncio.run(end())
    assert "shall I book" in first and second == third == "That's Dr Dev Malhotra, tomorrow at 9:30 AM. Shall I book it?"
    assert talk.booked() == [DEV] and done.startswith("Done")


@pytest.mark.parametrize("words", ["Doctor Dev Malhotra. Right?", "With Dev Malhotra?", "Dr Dev Malhotra"])
def test_checking_the_name_at_the_final_question_keeps_the_booking_open(phone, words):  # noqa: F811
    talk = call(phone, tell("Dr Dev Malhotra is free tomorrow at 9:30 AM. Would that work?", DEV), book(DEV))
    replies = says(talk, "Fever since two days, any time tomorrow", "Okay, please book it", words, "Yes")
    assert replies[2] == "Yes, Dr Dev Malhotra, tomorrow at 9:30 AM. Shall I book it?" and talk.booked() == [DEV]


# ------------------------------------------------------------ Kind words

def test_her_own_kind_words_stay_when_the_doctor_changes(phone):  # noqa: F811
    talk = call(phone, tell("Seven days of headaches must be so tiring. 11:00 PM isn't available, but Dr Aditi Narang in neurology has 10:00 AM and 10:30 AM tomorrow. "
                            "Would either work?", NEURO, NEURO_LATER))
    reply = says(talk, "I want an appointment tomorrow at 11 PM. I have headaches for seven days.")[0]
    assert reply.startswith("Seven days of headaches must be so tiring. 11:00 PM isn't possible, but Dr Dev Malhotra") and "orry" not in reply


def test_kind_words_carry_no_medical_opinion(phone):  # noqa: F811
    talk = call(phone, tell("I understand you're scared, but fever is very common in kids and we will help her. When would you like to bring her in?"))
    reply = says(talk, "My daughter has fever since last night, I'm really scared.")[0]
    assert reply == "I understand you're scared. When would you like to bring her in?"


def test_the_model_cannot_send_a_headache_away_without_asking(phone):  # noqa: F811
    talk = call(phone, tell("Oh, that's not nice. Since when?"), ("transfer_to_receptionist", {"reason": "emergency"}), ("transfer_to_receptionist", {"reason": "emergency"}))
    replies = says(talk, "I have a headache.", "Past two days. And now I am vomiting also.", "Yes")
    assert replies[1] == HEADACHE_CHECK and talk.log[1][2] == "emergency_check" and talk.log[2][2] == "phone_emergency"


def test_a_real_danger_sign_from_the_model_still_goes_straight_through(phone):  # noqa: F811
    talk = call(phone, tell("Oh, that's not nice. Since when?"), ("transfer_to_receptionist", {"reason": "emergency"}))
    says(talk, "I have a headache.", "Two days, and one side of my body has gone numb")
    assert talk.log[-1][2] == "phone_emergency"


@pytest.mark.parametrize("said, spoken", [
    ("Dr Dev Malhotra is our child doctor in paediatrics.", "Dr Dev Malhotra is in general medicine."),
    ("Dr Dev Malhotra, our paediatrician, can see her.", "Dr Dev Malhotra, in general medicine, can see her."),
    ("Our children's doctor, Dr Dev Malhotra, can see her.", "Dr Dev Malhotra, can see her."),
    ("Dr Dev Malhotra is our paediatric specialist in General Medicine.", "Dr Dev Malhotra is in general medicine."),  # The real Gemini, 31 December 2026.
    ("Dr Dev Malhotra, our pediatric doctor, can see her.", "Dr Dev Malhotra, in general medicine, can see her."),
    ("Dr Dev Malhotra is a cardiac specialist.", "Dr Dev Malhotra is in general medicine."),
    ("Dr Dev Malhotra is our general doctor.", "Dr Dev Malhotra is our general doctor."),
    ("Dr Dev Malhotra is our general medicine specialist.", "Dr Dev Malhotra is our general medicine specialist."),
])
def test_no_doctor_gets_a_title_of_another_department(phone, said, spoken):  # noqa: F811
    talk = call(phone, tell(f"Oh, that must be worrying. {said} When would you like to bring her in?"))
    assert says(talk, "My daughter has fever since last night, I'm really scared.")[0] == (
        f"Oh, that must be worrying. {spoken} When would you like to bring her in?")


def test_a_headache_with_vomiting_gets_the_question_too(phone):  # noqa: F811
    talk = call(phone, tell("Oh, that's not nice. Since when?"))
    assert says(talk, "I have a headache.", "Since yesterday, and I am vomiting also.")[1] == HEADACHE_CHECK


@pytest.mark.parametrize("words", ["Since yesterday, but no vomiting", "Since yesterday"])
def test_a_headache_without_vomiting_does_not(phone, words):  # noqa: F811
    talk = call(phone, tell("Oh, that's not nice. Since when?"), tell("Dr Dev Malhotra in general medicine can see you. When would you like to come?"))
    assert says(talk, "I have a headache.", words)[1] != HEADACHE_CHECK


# ------------------------------------------------------------ The call of 30 December 2026, 18:30

@pytest.mark.parametrize("slots", [(), (NEURO, NEURO_LATER)])
@pytest.mark.parametrize("asked", [True, False])
def test_the_general_doctor_also_comes_first_after_the_danger_question(phone, slots, asked):  # noqa: F811
    talk = call(phone, tell("Dr Aditi Narang in neurology can see you. When would you like to come?", *slots))
    talk.engine.when_asked = asked
    says(talk, "So hi, Meera. So I have a severe headache, like, around past one week.")
    reply = says(talk, "No. No. Just pain. That's it. But I want to visit your hospital.")[0]
    assert "Dr Dev Malhotra" in reply and "General Medicine" in reply and "Aditi" not in reply and reply.endswith("?")


def test_a_doctor_they_asked_for_before_the_danger_question_stays(phone):  # noqa: F811
    talk = call(phone, tell("Dr Aditi Narang in neurology can see you. When would you like to come?"))
    says(talk, "I have a severe headache and I want Dr Aditi Narang")
    assert "Aditi" in says(talk, "No, just the pain. I want to visit your hospital.")[0]
