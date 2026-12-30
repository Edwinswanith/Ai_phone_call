"""What Mira says about her calendar must be true, a stray word is not a name, and she says goodbye once."""

import asyncio
from datetime import date

import pytest

from app.api.mira_phone import UNFINISHED, PhoneMedia
from app.voice.mira_availability import best_slot, disproof, spoken_dates
from app.voice.mira_phone_identity import declines_more, patient_name
from test_mira_phone import phone  # noqa: F401
from test_mira_phone_understanding import HALF_PAST, TEN, ready, run

DOCTORS = [{"id": "D11", "name": "Dr Nisha Krishnan", "department": "General Medicine"},
           {"id": "D12", "name": "Dr Dev Malhotra", "department": "General Medicine"},
           {"id": "D01", "name": "Dr Ananya Deshmukh", "department": "Cardiology"}]


def day(doctor, on, *times):
    name = next(row["name"] for row in DOCTORS if row["id"] == doctor)
    return [{"id": f"{doctor}-{on}-{time}", "doctor_id": doctor, "doctor": name, "starts_at": f"{on}T{time}:00+05:30"} for time in times]


# The real calendar on 24 December 2026, with one evening doctor in another department.
SLOTS = [*day("D12", "2026-12-25", "09:00", "09:30", "10:00", "10:30", "11:00", "11:30"),
         *day("D11", "2026-12-25", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30"),
         *day("D12", "2026-12-28", "09:00", "09:30"), *day("D01", "2026-12-25", "17:00")]
ASKED = "So I want to book a consultant tomorrow at 5PM. For general checkup."


def check(text, caller="", reply=None, **options):
    options = {"slots": SLOTS, "doctors": DOCTORS, "today": date(2026, 12, 24), "last_day": "2026-12-29", "offered": SLOTS[:1]} | options
    return disproof(text, reply or text, caller, **options)


def test_the_wrong_answer_of_24_december_is_caught_and_corrected():
    reply = ("Tomorrow afternoon is fully booked. The latest time for general checkup tomorrow is Dr Dev Malhotra at 11:30 AM. "
             "Would that work?")
    for sentence in reply.split(". ")[:2]:
        kind, wrong = check(sentence, ASKED, reply, offered=[])
        slot, asked = best_slot(kind, wrong, ASKED)
        assert (slot["doctor"], slot["starts_at"][11:16], asked) == ("Dr Nisha Krishnan", "13:30", 17 * 60)


@pytest.mark.parametrize("text", [
    "Tomorrow is fully booked.", "There are no slots tomorrow afternoon.", "I don't have anything tomorrow afternoon.",
    "Nothing is free tomorrow afternoon.", "Tomorrow, everything is already taken.", "Dr Nisha isn't available tomorrow.",
    "1:30 PM isn't free tomorrow.", "The latest I have tomorrow is 11:30 AM with Dr Dev.", "The last slot tomorrow is 1:00 PM.",
    "The earliest tomorrow is 11:00 AM with Dr Nisha.", "Dr Dev's latest tomorrow is 11:00 AM.", "We're closed on Monday.",
    "Dr Dev is only free at 9:00 AM tomorrow.", "There's nothing after 12:30 PM tomorrow.", "Friday 25 December is fully booked.",
])
def test_a_false_statement_about_the_calendar_is_caught(text):
    assert check(text)


@pytest.mark.parametrize("text", [
    "5:00 PM isn't free tomorrow, but 1:30 PM is.", "There's nothing tomorrow evening.", "Dr Dev is fully booked tomorrow afternoon.",
    "The latest tomorrow is 1:30 PM with Dr Nisha.", "Dr Dev's latest tomorrow is 11:30 AM.", "We are closed on Sunday 27 December.",
    "The earliest tomorrow is 9:00 AM with Dr Dev.", "Saturday is fully booked.", "There's nothing after 1:30 PM tomorrow.",
    "I don't have the fees here, I'm afraid.", "You don't have any appointments tomorrow.", "Next Monday is fully booked.",
    "5 January is fully booked.", "Dr Dev can see you tomorrow at 9:00 AM.", "Is there no time that suits you tomorrow?",
    "I'm not sure I caught that.", "Tomorrow afternoon, Dr Dev is taken.", "Dr Nisha is free tomorrow at 11:00 AM.",
])
def test_a_true_or_unclear_statement_passes(text):
    assert check(text) is None


def test_the_doctor_the_caller_asked_about_is_the_one_checked():
    assert check("Tomorrow afternoon is fully booked.", "Is Dr Dev free tomorrow afternoon?") is None
    assert check("Tomorrow afternoon is fully booked.", only_doctor="D12") is None


def test_an_unclear_department_is_asked_about_and_not_guessed():
    assert check("Tomorrow is fully booked.", offered=[])[0] == "unclear"
    assert check("She is fully booked tomorrow.", offered=[]) is None


def test_days_are_read_as_people_say_them():
    today = date(2026, 12, 24)
    assert spoken_dates("day after tomorrow", today) == {date(2026, 12, 26)}
    assert spoken_dates("Monday 28 December", today) == spoken_dates("December 28", today) == {date(2026, 12, 28)}
    assert spoken_dates("2 January", today) == {date(2027, 1, 2)} and spoken_dates("next Monday", today) is None


def test_mira_says_the_open_time_in_place_of_her_wrong_answer(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.planned_text = "Can I come tomorrow at 5 PM?"
    result, reply = engine._execute("reply", {
        "text": "Sure, let me see. The latest tomorrow is Dr Asha Demo at 10 AM. Would that work?", "offered_slot_ids": [TEN]})
    assert reply.startswith("Sure, let me see. 5:00 PM isn't free. The closest I have is Dr Asha Demo tomorrow")
    assert "10:30 AM" in reply and reply.endswith("Would that work?") and reply.count("?") == 1
    assert result["outcome"] == "unsupported" and [slot["id"] for slot in engine.state.slots] == [HALF_PAST]


def test_yes_to_the_corrected_time_asks_the_booking_question(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.recognise()
        await caller.say("Can I come tomorrow at 5 PM for a fever")
        await caller.hear()
        await caller.say("My name is Vikram Kumar.")
        assert "10:30 AM" in caller.replies()[-1] and caller.engine.snapshot()["pending"]

    run(repo, docs, scenario, ("reply", {"text": "Dr Asha is fully booked tomorrow. Shall I look at another day?", "offered_slot_ids": []}))


@pytest.mark.parametrize("word", ["booking.", "Bookings", "rescheduling", "consultation", "checkup", "check up", "visit", "yeah"])
def test_a_leftover_word_is_not_a_name(word):
    assert patient_name(word) is None


@pytest.mark.parametrize("name", ["Vikram Kumar", "Kisho", "A. Rao", "Rita Thomas", "Mohammed Shafi", "Vijay"])
def test_real_names_are_still_names(name):
    assert patient_name(name) == name


def test_the_word_booking_after_the_name_question_does_not_fail_the_lookup(phone):  # noqa: F811
    _, repo, docs, _ = phone
    engine = ready(repo, docs)
    engine.new_number = False  # Several patients share this phone, so the name decides.
    assert "name" in engine.identity_turn("I booked it tomorrow 9 AM. So I want to reschedule that appointment", True).reply
    turn = engine.identity_turn("booking.", True)
    assert engine.name is None and "couldn't match" not in turn.reply and "name" in turn.reply


def test_only_an_unfinished_sentence_gets_extra_time():
    for text in ("So I want to reschedule that", "Oh, okay. Can I book the", "I want to come on"):
        assert UNFINISHED.search(text)
    for text in ("Book 9AM.", "Tomorrow at five", "My name is Vikram Kumar", "Okay.", "I want to reschedule that."):
        assert not UNFINISHED.search(text)


def test_the_answer_to_anything_else_is_understood():
    for words in ("no no yeah nothing", "no", "okay", "no thank you", "that's all thanks", "yeah nothing bye"):
        assert declines_more(words)
    for words in ("yes", "yeah", "yeah okay", "no i need another booking", "yes one more thing", "what about parking"):
        assert not declines_more(words)


def test_goodbye_is_said_once_even_when_the_caller_talks_over_it(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.booking_completed = True
        await caller.say("No. No. Yeah. Nothing.")
        await caller.say("Okay.")

    caller = run(repo, docs, scenario)
    assert sum("Take care!" in reply for reply in caller.replies()) == 1
    assert [event["event"] for event in caller.events].count("end_call") == 1 and not caller.sent()


def test_a_new_request_during_the_goodbye_keeps_the_call_open(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        caller.engine.booking_completed = True
        await caller.say("No, nothing.")
        await caller.say("Wait, how much is the fee?")

    caller = run(repo, docs, scenario, ("reply", {"text": "I don't have the fees here.", "offered_slot_ids": []}))
    assert "fees" in caller.replies()[-1] and "end_call" not in [event["event"] for event in caller.events]


def test_the_phone_line_closes_after_the_goodbye():
    async def body():
        media = PhoneMedia(None, "stream")
        await media.emit({"event": "end_call"})
        return media.stop_reason, media.done.is_set()

    assert asyncio.run(body()) == ("goodbye", True)
