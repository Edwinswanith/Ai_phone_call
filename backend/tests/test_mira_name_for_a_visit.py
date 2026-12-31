"""The call of 30 December 2026, 17:30. Mira asked for the name five times, because the model could not pass on the name it had understood."""

import pytest

from test_mira_phone import CALLER, phone  # noqa: F401
from test_mira_whole_calls import Talk, fill, kishos_visit, says, tell

ASK = "May I have your name, please?"


def move(name=None):
    return "get_patient_appointments", {"purpose": "move"} | ({"patient_name": name} if name else {})


def start(phone, *plans):  # noqa: F811
    """Two people share the phone, as on the real call, so the name alone opens nothing."""
    _, repo, docs, _ = phone
    fill(repo, docs, known="Kishore")
    docs.rows_by_name["patients"].append({"id": "P2", "name": "Isha", "phone_number": CALLER})
    kishos_visit(docs)
    docs.rows_by_name["appointments"][0]["patient_name"] = "Kishore"
    return Talk(repo, docs, *plans)


def test_replay_of_the_call(phone):  # noqa: F811
    talk = start(phone, move("Kishore"))
    replies = says(talk, "Hi, Meera. I want to reschedule my appointment.", "Sorry. That's not right. The Kishore k I s h o r e.", "Dr Vikram Balan")
    assert replies[0] == ASK
    assert "what day and time is your appointment" in replies[1]  # The name is taken, and the second check still stands.
    assert "Vikram" not in replies[1] and "What day would work better?" in replies[2]


def test_a_name_from_an_earlier_sentence_counts(phone):  # noqa: F811
    talk = start(phone, tell("Thank you. How can I help you today?"), move("Kishore"))
    replies = says(talk, "I want to reschedule my appointment.", "Sorry. That's not right. The Kishore, k I s h o r e. Kishore.",
                   "So I want to reschedule my appointment. So could you help me off that?")
    assert "what day and time is your appointment" in replies[2]


@pytest.mark.parametrize("words", ["It is spelled as k i s h o r e, that is it", "I already told you to write Kishore."])
def test_spelled_or_spoken(phone, words):  # noqa: F811
    talk = start(phone, move("Kishore"))
    assert "what day and time" in says(talk, "I want to reschedule my appointment.", words)[1]


def test_a_name_nobody_said_opens_nothing(phone):  # noqa: F811
    talk = start(phone, move("Kishore"))
    reply = says(talk, "I want to reschedule my appointment.", "So could you help me off that please?")[1]
    assert "name" in reply and talk.engine.name is None and not talk.engine.snapshot()["verified_patient"]


def test_the_same_question_is_not_asked_again_and_again(phone):  # noqa: F811
    talk = start(phone, *[move()] * 4)
    replies = says(talk, "I want to reschedule my appointment.", *["So I already told you, my name is. You know? Right?"] * 3)
    assert replies.count(ASK) == 1
    assert talk.log[-1][2] != "phone_handoff" and "book a new" in replies[-1]


def test_the_model_is_told_to_pass_the_name_on(phone):  # noqa: F811
    talk = start(phone)
    says(talk, "I want to reschedule my appointment.")
    asked = talk.engine.turn_config().system_instruction
    assert "existing visit and move it" in asked and "with patient_name" in asked and "Kishore" not in asked
