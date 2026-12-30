"""The caller's own day and time come first. Asked for by the user on 28 December 2026.

Mira names the doctor and asks when they would like to come. She offers times only when theirs is taken, or when they have none.
"""

import asyncio

import pytest

from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, find, tell

MEERA = tell("Sorry to hear that. Dr Meera Kulkarni in Orthopaedics is free tomorrow at 9:00 AM or 9:30 AM. Which suits you?", "D06-20261225-0900", "D06-20261225-0930")
MONDAY = tell("Dr Meera Kulkarni is free on Monday at 9:00 AM or 9:30 AM. Which suits you?", "D06-20261228-0900", "D06-20261228-0930")


def run(phone, *plans, lines, change=None, known="Kisho"):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    if change:
        change(docs)

    async def call():
        talk = Talk(repo, docs, *plans)
        talk.engine.ask_when = True
        return talk, [await talk.say(line) for line in lines]

    return asyncio.run(call())


def take(*slots):
    def change(docs):
        docs.rows_by_name["appointment_slots"] = [row for row in docs.rows_by_name["appointment_slots"] if row["id"] not in slots]
    return change


def test_the_problem_brings_a_doctor_and_a_question_but_no_times(phone):  # noqa: F811
    talk, replies = run(phone, MEERA, book("D06-20261228-1000"), lines=["I have knee pain", "Monday at 10 AM", "Yes"])
    assert "Meera Kulkarni" in replies[0] and replies[0].endswith("What day and time would you like to come?")
    assert " AM" not in replies[0] and "sorry" in replies[0].casefold()
    assert "10:00 AM" in replies[1] and "shall I book" in replies[1] and talk.booked() == ["D06-20261228-1000"]


def test_the_search_tool_does_not_offer_times_first_either(phone):  # noqa: F811
    _, replies = run(phone, find(caller_is_unwell=True), lines=["I have knee pain"])
    assert " AM" not in replies[0] and "PM" not in replies[0] and replies[0].endswith("What day and time would you like to come?")


def test_a_booking_prepared_without_any_wish_asks_first(phone):  # noqa: F811
    talk, replies = run(phone, book("D06-20261225-0900"), lines=["I have knee pain, book a doctor"])
    assert replies[0].endswith("What day and time would you like to come?") and not talk.engine.snapshot()["pending"]


def test_a_time_that_is_taken_brings_the_nearest_free_ones(phone):  # noqa: F811
    talk, replies = run(phone, MEERA, book("D06-20261228-1000"), change=take("D06-20261228-1000", "D05-20261228-1000"), lines=["I have knee pain", "Monday at 10 AM"])
    assert "Meera" in replies[1] and ("9:30 AM" in replies[1] or "10:30 AM" in replies[1]) and not talk.booked()


def test_a_day_without_a_time_asks_only_for_the_time(phone):  # noqa: F811
    talk, replies = run(phone, MONDAY, book("D06-20261228-1000"), lines=["I have knee pain, can I come on Monday?", "Ten", "Yes"])
    assert replies[0].endswith("What time would suit you on Monday?") and talk.booked() == ["D06-20261228-1000"]


@pytest.mark.parametrize("words", ("Any time is fine", "Monday", "You choose", "I don't know", "What times are free?"))
def test_it_is_asked_only_once(phone, words):  # noqa: F811
    """No preference, or only a day: now free times are a help."""
    _, replies = run(phone, MEERA, MONDAY, lines=["I have knee pain", words])
    assert "9:00 AM" in replies[1]


@pytest.mark.parametrize("words", ("I have knee pain, what times are available?", "Knee pain, I need the earliest slot", "My knee hurts badly, it's urgent",
                                   "Knee pain, any time tomorrow is fine", "I have knee pain, tomorrow morning please"))
def test_who_asks_for_the_free_times_hears_them_at_once(phone, words):  # noqa: F811
    _, replies = run(phone, MEERA, lines=[words])
    assert "9:00 AM" in replies[0]


def test_a_full_day_is_said_and_not_asked_about(phone):  # noqa: F811
    _, replies = run(phone, tell("On Sunday the clinic is closed. Dr Meera Kulkarni is free on Monday at 9:00 AM. Would that suit you?", "D06-20261228-0900"),
                     lines=["I have knee pain, can I come on Sunday?"])
    assert "Monday" in replies[0] and "9:00 AM" in replies[0]


def test_fever_still_goes_to_general_medicine(phone):  # noqa: F811
    _, replies = run(phone, tell("Dr Aditi Narang in Neurology is free tomorrow at 9:00 AM. Would that work?", "D07-20261225-0900"), lines=["I have fever and cold"])
    assert "General Medicine" in replies[0] and "Aditi" not in replies[0] and replies[0].endswith("What day and time would you like to come?")


@pytest.mark.parametrize(("words", "minute"), (("Ten", 600), ("Tomorrow eleven", 660), ("Tomorrow, 10.", 600), ("Monday evening five", 1020), ("Two please", 840)))
def test_a_bare_number_after_the_question_is_a_time(phone, words, minute):  # noqa: F811
    talk, _ = run(phone, MEERA, lines=["I have knee pain"])
    talk.engine._hear_wish(words)
    assert talk.engine.wish.times == (minute,)


def test_the_second_booking_is_asked_again(phone):  # noqa: F811
    _, replies = run(phone, MEERA, book("D06-20261228-1000"), tell("Dr Dev Malhotra in General Medicine is free on Monday at 9:30 AM. Would that work?", "D12-20261228-0930"),
                     lines=["I have knee pain", "Monday at 10 AM", "Yes", "Also my wife has fever, she needs a doctor"])
    assert " AM" not in replies[3] and "like to come?" in replies[3]


def test_the_named_day_is_kept_when_the_search_forgets_it(phone):  # noqa: F811
    """Found by random calls: "Monday please" was answered with Friday."""
    _, replies = run(phone, find(), find(), lines=["Bone pain, Monday please", "What times are free?"])
    assert replies[0].endswith("What time would suit you on Monday?")
    assert "Monday" in replies[1] and "Friday" not in replies[1]
