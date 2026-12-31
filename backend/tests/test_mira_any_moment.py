"""Patients say anything at any moment. Each sentence here was tried at every stage of a call on 28 December 2026.

Before that, "I want an appointment for my mother" was refused as a privacy question, "Will I get an SMS?" was booked as a patient's name,
and a question at the final booking question lost the booking.
"""

import asyncio

import pytest

from app.voice.mira_phone_identity import patient_name
from test_mira_another_doctor import DAY, neurology
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, kishos_visit, says, tell

ASK = tell("Dr Aditi Narang in neurology can see you. What day and time would you like?")
OFFER = tell("Dr Aditi Narang is free tomorrow at 11:00 AM or 11:30 AM. Which one suits you?", f"D07-{DAY}-1100", f"D07-{DAY}-1130")
TO_THE_QUESTION = ("I have a headache", "tomorrow", "11 AM")
ELEVEN, HALF_PAST = f"D07-{DAY}-1100", f"D07-{DAY}-1130"


def ready(phone, *plans, new=False):  # noqa: F811
    talk = neurology(phone, ASK, OFFER, *plans)
    if new:
        talk.docs.rows_by_name["patients"] = []
        talk = Talk(talk.engine.repo, talk.docs, ASK, OFFER, *plans)
        talk.engine.ask_when = talk.engine.ask_reason = True
    return talk


@pytest.mark.parametrize("words", [
    "I want an appointment for my mother", "My wife needs an appointment", "Can you book an appointment for my father?",
    "My mother has headache, she needs an appointment", "I need an appointment for my wife's knee pain", "One more appointment for my brother",
])
def test_an_appointment_for_the_family_is_not_a_privacy_question(phone, words):  # noqa: F811
    talk = neurology(phone, tell("Sure. What do they need to see the doctor about?"))
    assert says(talk, words) == ["Sure. What do they need to see the doctor about?"] and talk.engine.for_someone_else


@pytest.mark.parametrize("words", [
    "What time is my husband's appointment?", "Can you tell me my wife's appointment?", "My husband booked an appointment, when is it?",
    "Cancel my wife's appointment", "I need my mother's appointment details", "I want to know my son's appointment history",
])
def test_a_relatives_existing_visit_stays_private(phone, words):  # noqa: F811
    talk = neurology(phone, tell("Sure."))
    assert "only share" in says(talk, words)[0]


def test_yes_and_also_my_wife_books_both(phone):  # noqa: F811
    talk = ready(phone, ASK, tell("Dr Aditi Narang is free tomorrow at 11:30 AM. Would that work?", HALF_PAST))
    replies = says(talk, *TO_THE_QUESTION, "Yes, and also my wife needs an appointment", "She has headache", "tomorrow 11:30", "yes", "Meena", "Yes")
    assert "You're booked" in replies[3] and "for your wife" in replies[3] and "patient's name" in replies[6], talk.log
    assert talk.booked() == [ELEVEN, HALF_PAST]
    assert [row["name"] for row in talk.docs.rows_by_name["patients"]] == ["Kisho", "Meena"]


@pytest.mark.parametrize("words", ["My wife needs an appointment", "No, my wife needs an appointment", "Yes, book it for my wife",
                                   "Yes but my wife needs an appointment"])
def test_only_a_clear_yes_books_before_the_family(phone, words):  # noqa: F811
    talk = ready(phone, tell("Sure. What do they need to see the doctor about?"))
    says(talk, *TO_THE_QUESTION, words)
    assert not talk.booked()


@pytest.mark.parametrize("words", [
    "What is the consultation fee?", "Do I need to come fasting?", "Is the doctor a lady?", "Will I get an SMS?", "I am driving now",
    "You are not listening to me", "Where is the hospital?", "My headache is very bad", "Why are you asking again?",
])
def test_a_side_question_keeps_the_booking(phone, words):  # noqa: F811
    talk = ready(phone, tell("Hospital reception can tell you that."))
    replies = says(talk, *TO_THE_QUESTION, words, "Yes")
    assert "Hospital reception can tell you that." in replies[3] and replies[3].endswith("?") and "hall I book" in replies[3]
    assert talk.booked() == [ELEVEN], talk.log


@pytest.mark.parametrize("words", ["Wait, let me ask my wife", "Let me think about it", "One minute, I'll check"])
def test_a_pause_keeps_the_booking(phone, words):  # noqa: F811
    talk = ready(phone)
    assert says(talk, *TO_THE_QUESTION, words, "Okay, yes")[3] == "Of course, take your time." and talk.booked() == [ELEVEN]


@pytest.mark.parametrize("words", ["No", "Is there another doctor?", "What about Wednesday?", "I can't come tomorrow", "Let me ask for another time"])
def test_a_change_is_never_asked_again_as_the_same_booking(phone, words):  # noqa: F811
    talk = ready(phone, tell("Okay."), tell("Okay."))
    assert "Shall I book it, yes or no" not in says(talk, *TO_THE_QUESTION, words)[3] and not talk.booked()


@pytest.mark.parametrize("words, name", [("My name is Ravi", "Ravi"), ("Myself Ravi", "Ravi"), ("Ravi here", "Ravi"), ("This is Priya", "Priya")])
def test_a_name_in_the_middle_keeps_the_open_question(phone, words, name):  # noqa: F811
    talk = ready(phone)
    assert says(talk, "I have a headache", words)[1] == f"Thank you, {name}. What day and time would you like to come?"


def test_myself_ravi_at_the_final_question_changes_the_name(phone):  # noqa: F811
    talk = ready(phone)
    assert says(talk, *TO_THE_QUESTION, "Myself Ravi")[3].startswith("For Ravi,")


@pytest.mark.parametrize("words", [
    "Will I get an SMS?", "Shut up", "Hmm", "Tuesday", "Dr Aditi", "I will be late", "Same name", "It is private", "I forgot", "Next week",
    "Can I pay online?", "I have a complaint", "Headache", "I am driving now", "Hindi mein baat karo", "Only Sunday I am free", "I will call back",
    "Yes but can I come a little late?",
])
def test_other_words_never_become_the_patients_name(phone, words):  # noqa: F811
    talk = ready(phone, tell("Sure. What is your name, please?"), new=True)
    replies = says(talk, *TO_THE_QUESTION, words)
    assert "your name" in replies[2] and not replies[3].startswith("For ") and talk.engine.name is None, talk.log


@pytest.mark.parametrize("name", ["Meena Kumari", "Will Smith", "May Thomas", "Vali", "Om Prakash", "S. Rao", "Mohammed Abdul Kareem", "Joy", "Anand I",
                                  "Hari", "Sunny", "Baby Rani", "Tuesha", "Kamal Haasan", "D'Souza"])
def test_real_names_are_kept(name):
    assert patient_name(name) == name


def test_a_spelled_name_is_one_name():
    assert patient_name("M E E N A") == "Meena" == patient_name("M-E-E-N-A.")


@pytest.mark.parametrize("words, answer", [
    ("Cancel it", "dropped that request"), ("Leave it", "dropped that request"), ("I can't hear you", "see the doctor about?"),
])
def test_what_is_no_reason_for_a_visit(phone, words, answer):  # noqa: F811
    talk = ready(phone)
    replies = says(talk, "I want to see a neurology doctor", "tomorrow", "11 AM", words)
    assert "see the doctor about" in replies[2] and answer in replies[3], talk.log


def test_a_new_time_in_place_of_the_reason_counts(phone):  # noqa: F811
    talk = ready(phone, tell("Okay."))
    replies = says(talk, "I want to see a neurology doctor", "tomorrow", "11 AM", "No, 11:30")
    assert "11:00" not in replies[3], talk.log


@pytest.mark.parametrize("words, answer", [
    ("Why do you need it?", "nobody else can hear"), ("Cancel my appointment", "I can cancel it for you"), ("Leave it", "dropped that request"),
    ("What is the fee?", "Reception can tell you."), ("I can't hear you", "what day and time"),
])
def test_while_the_visit_is_still_private(phone, words, answer):  # noqa: F811
    talk = neurology(phone)
    kishos_visit(talk.docs, ELEVEN)
    talk = Talk(talk.engine.repo, talk.docs, tell("Reception can tell you."))
    replies = says(talk, "Can you check my appointment?", words)
    assert answer in replies[1] and "Aditi" not in replies[1] and not talk.engine.snapshot()["verified_patient"], talk.log


def test_a_side_answer_that_asks_something_is_left_alone(phone):  # noqa: F811
    talk = ready(phone, tell("Reception can tell you that. Do you still want that time?"))
    assert says(talk, *TO_THE_QUESTION, "What is the fee?")[3] == "Reception can tell you that. Do you still want that time?"


def test_an_invented_fee_is_replaced_and_the_booking_waits(phone):  # noqa: F811
    talk = ready(phone, tell("The fee is 500 rupees."))
    reply = says(talk, *TO_THE_QUESTION, "What is the fee?", "Yes")[3]
    assert "500" not in reply and "hall I book" in reply and "Which of those" not in reply and talk.booked() == [ELEVEN], talk.log


def test_the_yes_must_follow_the_question_that_was_heard(phone):  # noqa: F811
    talk = ready(phone, tell("Reception knows the fee."), tell("Sorry?"))

    async def call():
        for line in TO_THE_QUESTION:
            await talk.say(line)
        await talk.say("What is the fee?", heard=False)
        talk.engine.heard_readback = None
        await talk.say("Yes", interrupts=True)
        return talk.booked()

    assert asyncio.run(call()) == [], talk.log


# ---------------------------------------------------------------- The real model's own answers of 28 December 2026

def test_anything_else_does_not_lose_the_booking(phone):  # noqa: F811
    talk = ready(phone, tell("I don't have the fees here. Is there anything else about your appointment I can help with?"))
    replies = says(talk, *TO_THE_QUESTION, "What is the consultation fee?", "Yes")
    assert "anything else" not in replies[3] and "hall I book" in replies[3] and talk.booked() == [ELEVEN], talk.log


def test_yes_but_can_i_come_late(phone):  # noqa: F811
    talk = ready(phone, tell("I don't have the rule for coming late here, but we can keep your appointment at 11:00 AM.", ELEVEN))
    replies = says(talk, *TO_THE_QUESTION, "Yes but can I come a little late?", "Yes")
    assert "hall I book" in replies[3] and talk.booked() == [ELEVEN], talk.log


def test_another_doctor_is_not_the_same_doctor_again(phone):  # noqa: F811
    talk = ready(phone, tell("Dr Aditi Narang has slots tomorrow at 12:00 PM and 12:30 PM. Would you like one of those, or should I check Dr Siddharth Pillai?",
                             f"D07-{DAY}-1200", f"D07-{DAY}-1230"))
    reply = says(talk, "I have a headache", "tomorrow", "I can't come in the morning. Is there any other neurology doctor in the afternoon?")[2]
    assert reply.startswith("Dr Siddharth Pillai, also in Neurology, has no open time") and "Wednesday 30 December at 1:00 PM" in reply, talk.log


def test_nobody_works_in_the_evening(phone):  # noqa: F811
    talk = ready(phone, tell("Dr Aditi Narang has no evening slots tomorrow. Would you like to see Dr Siddharth Pillai in Neurology, or choose another day?"))
    replies = says(talk, "I have a headache", "tomorrow", "I am working, only evening I can come", "Okay", "Yes")
    assert "nobody in Neurology has a time that late" in replies[2] and "1:30 PM" in replies[2] and "Siddharth Pillai" in replies[2], talk.log
    assert talk.booked() == ["D08-20261230-1330"], talk.log


@pytest.mark.parametrize("later", [False, True])
def test_nobody_on_sunday(phone, later):  # noqa: F811
    talk = ready(phone)
    if later:
        talk.docs.add("appointment_slots", {"id": "D07-20270104-1000", "doctor_id": "D07", "starts_at": "2027-01-04T10:00:00+05:30",
                                            "ends_at": "2027-01-04T10:30:00+05:30"})
    talk = Talk(talk.engine.repo, talk.docs, ASK, ("find_appointments", {"department_id": "neurology", "date": "2027-01-03"}))
    talk.engine.ask_when = True
    reply = says(talk, "I have a headache", "You are not listening to me! I said I can come only on Sunday")[1]
    assert "orry" in reply and "on Sunday" in reply and "nobody in Neurology" in reply and ("Monday 4 January" in reply) is later, talk.log
