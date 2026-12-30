"""What a caller says about tablets and treatment. Told: noted for the doctor. Asked: only a doctor can say. Dangerous: 112."""

import asyncio

import pytest

from app.services.mira_safety import EMERGENCY, POSSIBLE_EMERGENCY
from app.voice.mira_phone_identity import MEDICAL_ADVICE, clean_reply
from app.voice.mira_visit import concerns, rule_note
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, tell


@pytest.mark.parametrize("words", (
    "I took ten tablets by mistake", "My son swallowed 10 pills accidentally", "I took all the tablets at once", "By mistake my mother took five tablets",
    "She took a full strip of tablets by mistake", "After taking the tablet I got rashes and my face is swelling", "My lips are swollen after the injection",
    "My tongue is swelling and I ate peanuts", "Swelling on my face after antibiotics", "I took too many tablets",
))
def test_these_are_emergencies(words):
    assert EMERGENCY.search(clean_reply(words))


@pytest.mark.parametrize("words", (
    "I took ten tablets over five days", "I took two tablets", "I take many medicines", "I finished all the tablets", "I took paracetamol but no use",
    "I took tablets, no face swelling", "My tooth is paining and my face is swollen", "I have throat swelling", "Last week I took ten tablets by mistake",
    "I am taking two tablets together", "After the injection my arm is swelling", "I have a skin allergy", "I came to the wrong department by mistake",
))
def test_these_are_not(words):
    assert not EMERGENCY.search(clean_reply(words)) and not POSSIBLE_EMERGENCY.search(clean_reply(words))


@pytest.mark.parametrize("words", ("I took the wrong tablet by mistake", "My tongue is swelling", "My daughter ate my tablets by mistake"))
def test_mira_asks_whether_it_is_happening_now(words):
    assert not EMERGENCY.search(clean_reply(words)) and POSSIBLE_EMERGENCY.search(clean_reply(words))


@pytest.mark.parametrize("words", (
    "What tablet should I take?", "Can I take Dolo now?", "Can I take one Dolo?", "Should I stop my tablets before coming?", "Is it okay to take antibiotics?",
    "Can I continue my medicine?", "Do I need to stop my BP tablets?", "Is Dolo safe?", "Can you prescribe something for me?", "Shall I give him the syrup?",
    "Is it safe to use the eye drops?", "Which medicine is good for fever?", "Can my mother take paracetamol?",
))
def test_asking_for_advice(words):
    assert MEDICAL_ADVICE.search(clean_reply(words))


@pytest.mark.parametrize("words", (
    "My doctor prescribed eye drops but no use", "I took paracetamol but the pain is there", "I am already taking BP tablets", "I need treatment for my knee",
    "Can I take an appointment for general medicine?", "Can I take appointment in medicine department", "Can I come after taking my tablets?",
    "I had an operation last year", "Can I use this number to book?", "Shall I bring my medicines?", "Is general medicine good for fever?",
))
def test_only_telling_or_booking(words):
    assert not MEDICAL_ADVICE.search(clean_reply(words))


@pytest.mark.parametrize(("words", "notes"), (
    ("I have eye pain, I took paracetamol but it's not reducing", "I took paracetamol but it's not reducing"), ("I am already taking BP tablets", "I am already taking BP tablets"),
    ("My doctor prescribed eye drops but no use", "My doctor prescribed eye drops but no use"), ("I had an operation in my knee last year.", "I had an operation in my knee last year"),
    ("I am allergic to penicillin", "I am allergic to penicillin"), ("Can I take Dolo?", None), ("I have fever", None), ("Can I take an appointment on Monday?", None),
))
def test_the_backup_note_keeps_medicines_operations_and_allergies(words, notes):
    assert rule_note([(words, False)])["notes"] == notes


def test_a_medicine_is_not_the_reason_for_the_visit():
    assert concerns("I am already taking BP tablets") == [] and concerns("My BP is high") == ["Blood pressure"]
    assert concerns("I am allergic to penicillin") == [] and concerns("I have a skin allergy") == ["Skin allergy or rash"]


def run(phone, *plans, lines):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, *plans)
        talk.engine.ask_when = talk.engine.ask_reason = True
        return talk, [await talk.say(line) for line in lines]

    return asyncio.run(call())


def test_a_whole_call_with_a_tablet(phone):  # noqa: F811
    talk, replies = run(
        phone, tell("Oh, that sounds painful. Since when has it been like this?"),
        tell("I'll note that for the doctor. Dr Meera Kulkarni in Orthopaedics can see you. When would you like to come?"), book("D06-20261228-1000"),
        lines=["I have knee pain", "One week. My doctor prescribed tablets but no use", "Can I take Dolo till then?", "Monday at 10", "Yes"])
    assert "note that for the doctor" in replies[1]
    assert replies[2] == "I can't advise on medicines or treatment, but a doctor can. What day and time would you like to come?"
    row = next(row for row in talk.docs.rows_by_name["appointments"] if row["status"] == "confirmed")
    assert row["slot_id"] == "D06-20261228-1000" and row["visit"]["concern"] == "Knee pain" and row["visit"]["duration"] == "One week"
    assert row["visit"]["notes"] == "My doctor prescribed tablets but no use"


def test_too_many_tablets_get_112_and_no_booking(phone):  # noqa: F811
    _, replies = run(phone, lines=["I took ten tablets by mistake"])
    assert "1 1 2" in replies[0] and "Dr" not in replies[0]
