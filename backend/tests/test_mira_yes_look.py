"""The call of 28 December 2026, 16:47. It booked, but five answers were written wrongly and Mira followed the wrong words."""

import asyncio
from datetime import date

import pytest

from app.voice.mira_phone_identity import agrees, declines_more
from app.voice.mira_wishes import read_wish
from test_mira_muffled_line import line_for
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import WHEN, quick
from test_mira_whole_calls import says, tell

PENDING = {"operation": "book", "slot": {"starts_at": "2026-12-25T12:30:00+05:30", "doctor": "Dr Meera Kulkarni"}}
DAY_OFFER = "Tomorrow, Dr Meera Kulkarni is free at 9:00 AM and 9:30 AM. Which one suits you?"


def asked_when(phone, *plans):  # noqa: F811
    talk = quick(phone, *plans)
    talk.engine.name, talk.engine.talk_doctor, talk.engine.when_asked, talk.engine.last_reply = "Kishore", "D06", True, WHEN
    return talk


def test_the_call_of_16_47_goes_straight_to_the_booking(phone):  # noqa: F811
    talk = quick(phone, tell("Oh, I see. Since when have you been having this knee pain?"), tell(WHEN),
                 tell(DAY_OFFER, "D06-20261225-0900", "D06-20261225-0930"))
    replies = says(talk, "My name is Kishore.", "So I would like to book an appointment.", "I have a knee pain.", "First two days.", "Like, I would like to reschedule tomorrow.", "Yeah. 9:30AM is okay.", "Yes. Look.", "So no. No. No.")[4:]
    assert replies[0] == DAY_OFFER
    assert "9:30 AM" in replies[1] and "shall I book" in replies[1]
    assert replies[2].startswith("Done, Kishore.") and talk.booked() == ["D06-20261225-0930"]
    assert talk.log[-1][2] == "phone_goodbye" and talk.engine.generate.await_count == 3


@pytest.mark.parametrize("words", ["I want to reschedule my appointment to tomorrow", "I already booked, I want to reschedule"])
def test_a_visit_they_really_have_is_still_looked_up(phone, words):  # noqa: F811
    talk = asked_when(phone, ("get_patient_appointments", {"purpose": "move"}))
    assert "I don't see an appointment" in says(talk, words)[0]


def test_asking_to_book_again_keeps_the_day(phone):  # noqa: F811
    talk = asked_when(phone)
    talk.engine.last_reply = "Would you like to book a new visit?"
    talk.engine.asked = talk.engine.asked.__class__(days=frozenset({date(2026, 12, 25)}))
    assert says(talk, "I would like to book an appointment.")[0] == DAY_OFFER


@pytest.mark.parametrize("words, after, times", [("I will see tomorrow after 12:30AM", 750, ()), ("tomorrow at 12:30 AM", None, (750,)), ("at 12 a.m.", None, (720,)),
                                                 ("after 11:30 AM", 690, ()), ("at 9 AM", None, (540,))])
def test_half_past_twelve_is_at_noon(words, after, times):
    wish = read_wish(words, date(2026, 12, 24))
    assert (wish.after, wish.times) == (after, times)


@pytest.mark.parametrize("words, yes", [("Yes. Look.", True), ("Yes, booked.", True), ("Yeah. Yeah. Boogie.", True), ("Look.", False), ("Yes. Look, not that one.", False),
                                        ("No. Look.", False), ("Yes. Look, tomorrow at 9 AM", False), ("Yes? Look?", False)])
def test_yes_book_is_a_yes(words, yes):
    assert agrees(words, PENDING) == yes


def test_yes_look_never_cancels_or_moves():
    assert not agrees("Yes. Look.", PENDING | {"operation": "cancel"}) and not agrees("Yes. Look.", PENDING | {"operation": "reschedule"})


@pytest.mark.parametrize("words, done", [("so no no no", True), ("um nothing", True), ("well thank you", True), ("so", False), ("so yes", False), ("so no i want another", False)])
def test_so_no_no_ends_the_call(words, done):
    assert declines_more(words) == done


def test_a_farewell_of_the_model_is_a_goodbye(phone):  # noqa: F811
    talk = asked_when(phone, tell("Alright, take care and have a good day!"))
    says(talk, "I have to ask at home first and then I call again")
    assert talk.log[-1][2] == "phone_goodbye"


def test_mira_waits_for_the_name_after_hi_meera(phone):  # noqa: F811
    async def call():
        line = line_for(phone).voice
        assert line._pause("Hi, Meera.") == line._pause("Hi, Mira.") == .9
        assert line._pause("This is.") == line._pause("My name is.") == .6
        assert line._pause("I have a headache.") == line._pause("Yes, that works.") == line._pause("Yes.") == 0

    asyncio.run(call())


def test_after_half_past_twelve_never_gets_a_morning_time(phone):  # noqa: F811
    talk = asked_when(phone, tell("Dr Meera Kulkarni is free tomorrow at 9:00 AM. Would that work?", "D06-20261225-0900"))
    reply = says(talk, "I will see tomorrow after 12:30AM.")[0]
    assert "9:00 AM" not in reply and "9:30 AM" not in reply, reply
