"""Mira has no list of sentences to recognise. The model works out the meaning, and the code only keeps it true, private and safe."""

import pytest

from app.voice.mira_phone_identity import CLOCK, PHONE_CONFIG  # noqa: F401
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import Talk, book, fill, says, tell


@pytest.mark.parametrize("words", [
    "I have an old prescription from another doctor", "My mother has a history of sugar and needs a checkup", "What all you can do for me?",
    "Which sections are there?", "Can I walk in?", "I need someone to ring me", "Is parking there?", "My test results came, I want to show them to a doctor"])
def test_no_fixed_reply_comes_before_the_model(phone, words):  # noqa: F811
    assert says(quick(phone, tell("Sure, tell me more.")), words) == ["Sure, tell me more."]


def test_a_doctor_is_only_named_with_their_own_department(phone):  # noqa: F811
    talk = quick(phone, tell("Dr Dev Malhotra in paediatrics can see them. When would you like to come?"))
    assert "Dr Dev Malhotra in general medicine" in says(talk, "Baby is not drinking milk since yesterday")[0]


@pytest.mark.parametrize("text, spoken", [
    ("Thalai valikku Dr Dev Malhotra general medicine-la paarkalaam. Eppo varaninga?", False), ("Aapko kab aana hai, kal subah theek rahega?", False),
    ("Sure, take your time.", True), ("Dr Dev Malhotra can see you. When would you like to come?", True), ("Poor thing. Since when?", True)])
def test_mira_only_speaks_english(phone, text, spoken):  # noqa: F811
    reply = says(quick(phone, tell(text)), "Token venum, thalai vali")[0]
    assert (reply == text) is spoken and "varaninga" not in reply and "subah" not in reply


def test_another_reason_than_expected_is_not_swallowed(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"), tell("I can't see the parking from here."), book("D06-20261230-1100"))
    talk.engine.ask_reason = True
    replies = says(talk, "Wednesday 11 with Dr Meera", "There should be some place for my car, I hope", "Nothing much")
    assert "what would you like to see the doctor about" in replies[0] and replies[1].startswith("I can't see the parking")
    assert "They already chose Dr Meera Kulkarni" in talk.engine.turn_config().system_instruction and not talk.booked()


def test_the_booking_is_asked_again_after_a_side_question_at_the_end(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"), tell("I don't have the fees here."))
    replies = says(talk, "Knee pain, Wednesday 11 with Dr Meera", "How much it will cost?", "Yes")
    assert replies[1].startswith("I don't have the fees here.") and "?" in replies[1] and talk.booked() == ["D06-20261230-1100"]


# ---------------------------------------------------------------- What the real model said on 29 December 2026
def test_invented_minutes_become_a_little_early(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"), tell("It is best to arrive about 15 minutes before your appointment time."),
                tell("I have noted it down for knee pain. Would you like to check anything else?"))
    replies = says(talk, "Knee pain, Wednesday 11 with Dr Meera", "Yes", "So how early I should be there", "For which problem did you write it down")
    assert replies[2].startswith("Please come a little early.") and "15" not in replies[2]
    assert replies[3] == "I have noted it down for knee pain."


def test_an_invented_desk_is_not_named(phone):  # noqa: F811
    reply = says(quick(phone, tell("I don't have access to scan reports here. You can check directly at the hospital's radiology desk.")),
                 "My scan report is ready or not, can you tell")[0]
    assert reply.startswith("I don't have access to scan reports here.") and "desk" not in reply and reply.count("don't have") == 1


def test_good_times_come_without_an_excuse(phone):  # noqa: F811
    talk = quick(phone, tell("Dr Vikram Balan has parking after lunch at 1:00 PM and 1:30 PM.", "D05-20261230-1300", "D05-20261230-1330"))
    engine = talk.engine
    engine.name, engine.talk_doctor, engine.reason_asked, engine.when_asked, engine.ask_reason = "Anita", "D05", True, True, False
    reply = says(talk, "Both I can't, after lunch something is there?")[0]
    assert "I don't have that information" not in reply and "1:00 PM" in reply
