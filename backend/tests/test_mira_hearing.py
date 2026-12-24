"""Accents and similar-sounding words: the model is told what the caller may have meant."""

import re

import pytest

from app.voice.mira_hearing import likely_doctors
from test_mira_phone import phone  # noqa: F401
from test_mira_phone_understanding import TEN, ready, run

DOCTORS = ["Dr Nisha Krishnan", "Dr Dev Malhotra", "Dr Meera Kulkarni", "Dr Vikram Balan", "Dr Ananya Deshmukh", "Dr Rohan Iyer",
           "Dr Kavya Menon", "Dr Neel Shah", "Dr Tara Sen", "Dr Isha Bhat", "Dr Rahul Das", "Dr Diya Rao", "Dr Arvind Sethi"]
CALLER_WORDS = [
    "I have a heavy fever, so I want to book a appointment. So could you help me with that?",
    "So so what type of doctors in your hospitals had", "So there is any other doctor available?",
    "One thing one thing I can do. So tomorrow... So what time you say for me?", "11:30, works for me. Suppose if there any traffic",
    "So could you arrange this order like, within a thirty minutes or any alternative times it would be works for me",
    "I would like to also book an appointment for my colleague. So that's also possible for your hospital.",
    "So past one week, I had a heavy fever, so I would like to book a appointment for your hospital to see the doctor.",
]


@pytest.mark.parametrize("heard, doctor", [
    ("I want to see Nishan Krishna", "Dr Nisha Krishnan"), ("book with dave malotra please", "Dr Dev Malhotra"),
    ("is doctor mira kulkarny there", "Dr Meera Kulkarni"), ("give me vikrom balance", "Dr Vikram Balan"),
    ("doctor cavia menan tomorrow", "Dr Kavya Menon"), ("doctor neil sha", "Dr Neel Shah"), ("the doctor arwind shetty", "Dr Arvind Sethi"),
])
def test_accented_doctor_names_are_recognised(heard, doctor):
    assert doctor in [name for _, name in likely_doctors(heard, DOCTORS)]


@pytest.mark.parametrize("words", CALLER_WORDS)
def test_ordinary_sentences_from_real_calls_give_no_false_names(words):
    assert likely_doctors(words, DOCTORS) == []


def test_a_correct_name_needs_no_hint():
    assert likely_doctors("I go with Nisha Krishnan", DOCTORS) == []


def test_unclear_words_and_sounds_reach_the_model_without_changing_the_callers_words(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        caller.engine.name = "Kisho"
        await caller.say("Can I see doctor Asa Dimo about my favour", "favour")

    caller = run(repo, docs, scenario, ("reply", {"text": "Oh, a fever? Dr Asha Demo is free tomorrow at 10 AM.", "offered_slot_ids": [TEN]}))
    assert caller.sent() == ["Can I see doctor Asa Dimo about my favour"]
    instruction = caller.engine.generate.await_args.args[1].system_instruction
    now = instruction.split("Right now:")[1]
    assert re.search(r"unsure of these words[^.]*favour", now) and "may be Dr Asha Demo" in now and "Kisho" not in now
    assert not docs.rows_by_name["appointments"]


def test_a_sound_hint_never_books_by_itself(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.name = "Kisho"
    turn = engine._run_action("prepare_booking", {"slot_id": TEN})
    assert "Dr Asha Demo" in turn.reply and turn.pending and not docs.rows_by_name["appointments"]
