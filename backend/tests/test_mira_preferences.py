"""What the caller refused or asked for stays true until the booking ends, whatever the model answers. One test per rule."""

import asyncio
import json
import random
import re

import pytest

from app.services.mira_appointments import MiraError
from app.services.mira_gemini import function_reply
from test_mira_phone import CALLER, phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, tell

NINE = tell("On Monday, Dr Meera Kulkarni is free at 9:00 AM or 9:30 AM. Which one works for you?", "D06-20261228-0900", "D06-20261228-0930")
ELEVEN = tell("Dr Meera Kulkarni is free on Monday at 11:00 AM. Would that work?", "D06-20261228-1100")
VIKRAM = tell("Dr Vikram Balan is free on Monday at 11:30 AM. Would that work?", "D05-20261228-1130")


def close(docs, *slots):
    docs.rows_by_name["appointment_slots"] = [row for row in docs.rows_by_name["appointment_slots"] if not row["id"].startswith(slots)]


def only(docs, *slots):
    """On Monday 28 December, orthopaedics has these times only."""
    docs.rows_by_name["appointment_slots"] = [
        row for row in docs.rows_by_name["appointment_slots"]
        if not row["id"].startswith(("D05-20261228", "D06-20261228")) or row["id"] in slots]


def take(docs, slot):
    """Another caller books this time now."""
    row = next(row for row in docs.rows_by_name["appointment_slots"] if row["id"] == slot)
    docs.rows_by_name["appointments"].append({"id": "OTHER", "slot_id": slot, "doctor_id": row["doctor_id"], "patient_id": "P9", "status": "confirmed",
                                              "starts_at": row["starts_at"], "ends_at": row["ends_at"], "version": 1})


def run(phone, *plans, lines, change=lambda docs: None, known="Kisho"):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    change(docs)

    async def call():
        talk = Talk(repo, docs, *plans)
        return talk, [await talk.say(line) for line in lines]

    return asyncio.run(call())


# 1 and 2. Refused times.
@pytest.mark.parametrize("refusal", (
    "Neither works for me.", "Neither 9 nor 9:30 works for me.", "Those times don't work for me.", "Both are not okay for me",
    "9 AM and 9:30 is not work for me", "I can't come at 9 or 9:30", "No, 9 and 9:30 are not possible",
))
def test_monday_nine_and_half_past_nine_are_never_offered_again(phone, refusal):  # noqa: F811
    # The model offers the refused times again and again, and then tries to book one of them.
    talk, replies = run(phone, NINE, NINE, NINE, book("D06-20261228-0900"),
                        lines=["I have bone pain. Can I come on Monday?", refusal, "What else is there?", "Okay, please go ahead"])
    assert "9:00 AM or 9:30 AM" in replies[0]
    for reply in replies[1:]:
        assert "9:00" not in reply and "9:30" not in reply, reply
        assert not (pending := talk.engine.snapshot()["pending"]) or pending["slot"]["id"][-4:] not in ("0900", "0930")
    assert "Meera" in replies[1] and "10:00 AM or 10:30 AM" in replies[1]
    assert talk.booked() == []


def test_a_refused_time_comes_back_only_when_the_caller_asks_for_it(phone):  # noqa: F811
    talk, replies = run(phone, NINE, ELEVEN, book("D06-20261228-0900"), lines=[
        "I have bone pain. Can I come on Monday?", "Neither works for me.", "Actually 9 AM on Monday is fine, please book it", "Yes"])
    assert "9:00 AM" in replies[2] and talk.booked() == ["D06-20261228-0900"]


# 3. Ranges and parts of the day.
@pytest.mark.parametrize(("words", "first", "last"), (
    ("9 to 10 doesn't work for me", "10:30", "13:30"), ("Not before 10 AM", "10:00", "13:30"), ("Anything after 10", "10:00", "13:30"),
    ("I am only available after 10", "10:00", "13:30"), ("only in the afternoon", "12:00", "16:30"), ("after lunch please", "13:00", "13:30"),
    ("No, it must be between 10 and 11", "10:00", "11:00"),
))
def test_hours_are_applied_to_the_real_schedule(phone, words, first, last):  # noqa: F811
    talk, _ = run(phone, NINE, *[NINE] * 1, lines=["I have bone pain. Can I come on Monday?", words])
    offered = [slot["starts_at"][11:16] for slot in talk.engine.state.slots]
    assert all(first <= time <= last for time in offered), offered
    assert "9:00" not in talk.log[-1][1] and "9:30" not in talk.log[-1][1], talk.log[-1]
    assert offered or "Which other day or time" in talk.log[-1][1]


def test_an_evening_with_nothing_open_is_said_and_not_invented(phone):  # noqa: F811
    talk, replies = run(phone, NINE, NINE, lines=["I have bone pain. Can I come on Monday?", "I need an evening appointment"])
    assert "Dr Meera Kulkarni has no open time in the evening" in replies[1] and "Would you like to see Dr Vikram Balan instead?" in replies[1]


def test_hours_stay_true_later_in_the_call(phone):  # noqa: F811
    talk, replies = run(phone, NINE, ELEVEN, tell("Dr Meera Kulkarni is free on Tuesday at 9:00 AM. Okay?", "D06-20261229-0900"),
                        lines=["I have bone pain. Can I come on Monday?", "Not before 10 AM", "What about Tuesday?"])
    assert "Tuesday" in replies[2] and "9:00" not in replies[2] and "10:00 AM" in replies[2]


def test_mira_asks_which_hours_suit_after_a_refusal(phone):  # noqa: F811
    _, replies = run(phone, NINE, ELEVEN, lines=["I have bone pain. Can I come on Monday?", "Neither works for me."])
    assert replies[1].endswith("what time suits you better?")


# 4. Another doctor.
def test_another_doctor_is_not_offered_while_the_first_one_is_free(phone):  # noqa: F811
    _, replies = run(phone, NINE, VIKRAM, lines=["I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me"])
    assert "Meera" in replies[1] and "Vikram" not in replies[1]


def test_another_doctor_needs_a_reason_the_same_department_and_a_yes(phone):  # noqa: F811
    talk, replies = run(phone, NINE, VIKRAM, book("D05-20261228-1130"),
                        change=lambda docs: only(docs, "D06-20261228-0900", "D06-20261228-0930", "D05-20261228-1130"),
                        lines=["I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me", "Yes, that is fine"])
    assert "Dr Meera Kulkarni has no other open time" in replies[1]
    assert "Dr Vikram Balan, also in Orthopaedics" in replies[1] and "Would you like to see Dr Vikram Balan instead?" in replies[1]
    assert "Vikram" in replies[2] and talk.booked() == []  # A yes to the doctor is not yet a yes to the booking.


def test_a_doctor_of_another_department_is_never_the_alternative(phone):  # noqa: F811
    _, replies = run(phone, NINE, NINE, change=lambda docs: only(docs, "D06-20261228-0900", "D06-20261228-0930"),
                     lines=["I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me"])
    assert "Dr Meera Kulkarni has no other open time" in replies[1] and not any(name in replies[1] for name in ("Nisha", "Dev", "Aditi", "Siddharth"))


# 5 and 6. Consent, a live check and the truth about the result.
READY = ("I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me", "11 AM is fine")


@pytest.mark.parametrize("answer", ("Hmm", "Um, wait", "What time did you say?", "Which doctor is it?", "I'm not sure", "Hello?", "No"))
def test_only_a_clear_yes_books(phone, answer):  # noqa: F811
    talk, replies = run(phone, NINE, ELEVEN, book("D06-20261228-1100"), *[tell("Shall I wait?")] * 2, lines=[*READY, answer])
    assert "11:00 AM" in replies[2] and talk.booked() == [] and "booked with" not in replies[3]


def test_yes_books_exactly_what_was_read_back(phone):  # noqa: F811
    talk, replies = run(phone, NINE, ELEVEN, book("D06-20261228-1100"), lines=[*READY, "Yes"])
    assert all(part in replies[2] for part in ("Meera", "Monday", "11:00 AM")) and "booked with" not in replies[2]
    assert talk.booked() == ["D06-20261228-1100"] and "booked with" in replies[3]


def test_a_time_taken_before_the_yes_is_not_announced_as_booked(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, NINE, ELEVEN, book("D06-20261228-1100"), book("D06-20261228-1130"))
        for line in READY:
            await talk.say(line)
        take(docs, "D06-20261228-1100")
        reply = await talk.say("Yes")
        assert "just taken, so nothing is booked" in reply and "9:00" not in reply and "9:30" not in reply and "11:00" not in reply
        assert "Meera" in reply and "Monday" in reply and reply.endswith("?")
        assert [row["id"] for row in docs.rows_by_name["appointments"] if row["status"] == "confirmed"] == ["OTHER"]
        await talk.say("11:30 is fine")
        await talk.say("Yes")
        assert talk.booked() == ["D06-20261228-1100", "D06-20261228-1130"]  # The other caller's, then this one's.

    asyncio.run(call())


def test_a_failed_save_is_never_called_booked(phone, monkeypatch):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, NINE, ELEVEN, book("D06-20261228-1100"))
        for line in READY:
            await talk.say(line)
        real = repo._transaction

        def broken(*, write=False):
            if write:
                raise MiraError("database_unavailable", "The database is unavailable.", 503)
            return real(write=write)

        monkeypatch.setattr(repo, "_transaction", broken)
        try:
            reply = await talk.say("Yes")
        except MiraError:
            reply = ""  # The phone layer then says that it could not be saved.
        assert "is booked" not in reply.lower() and talk.booked() == []

    asyncio.run(call())


# The state itself.
def test_the_state_of_the_booking_is_kept_and_given_to_the_model(phone):  # noqa: F811
    talk, _ = run(phone, NINE, ELEVEN, lines=["I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me"])
    state = talk.engine.preferences()
    assert (state["patient"], state["specialty"], state["doctor"], state["days"]) == ("existing", "Orthopaedics", "Dr Meera Kulkarni", ["2026-12-28"])
    assert {"09:00", "09:30"} <= set(state["refused_times"]) and state["status"] == "choosing"
    assert any("2026-12-28 09:00" in slot for slot in state["offered"])
    sent = json.dumps(str(talk.engine.generate.await_args_list[-1]))
    assert "stays true" in sent and "09:30" in sent


def test_the_state_says_booked_only_after_the_yes(phone):  # noqa: F811
    talk, _ = run(phone, NINE, ELEVEN, book("D06-20261228-1100"), lines=READY)
    assert talk.engine.preferences()["status"] == "waiting_for_yes"
    talk2 = asyncio.run(talk.say("Yes"))
    assert "booked with" in talk2 and talk.engine.preferences()["status"] == "booked"


def test_an_unknown_number_with_an_appointment_is_asked_if_this_is_a_new_visit(phone):  # noqa: F811
    talk, replies = run(phone, ("get_patient_appointments", {}), known=None, lines=["I already have an appointment, please check it"])
    assert "another phone" in replies[0] and "book a new visit" in replies[0] and talk.engine.preferences()["patient"] == "new"


HOURS_SAID = (("Not before 10 AM", 600, 1440), ("Anything after 11", 660, 1440), ("only in the afternoon", 720, 1019), ("I prefer after lunch", 780, 1440),
              ("9 to 10 doesn't work for me", 601, 1440), ("Only before 11 AM please", 0, 660))
REFUSALS = ("Neither works for me.", "Those don't work for me", "That doesn't suit me", "No, that is not okay for me", "{} is not possible for me", "I can't come at {}")


def clocks(reply):
    reply = re.sub(r"(?:after|before|between) \d+:\d\d [AP]M(?: and \d+:\d\d [AP]M)?", "", reply)  # Their own limit, said back to them.
    return {f"{int(hour) % 12 + 12 * (half == 'P'):02d}:{minute}" for hour, minute, half in re.findall(r"(\d{1,2}):(\d\d) ([AP])M", reply)}


async def refusing_call(rng, repo, docs):
    """The caller refuses offers and gives hours. The model answers with any orthopaedic time at all, also refused ones."""
    slots = [row["id"] for row in docs.rows_by_name["appointment_slots"] if row["id"].startswith(("D05-20261228", "D06-20261228", "D05-20261229", "D06-20261229"))]
    names = {"D05": "Dr Vikram Balan", "D06": "Dr Meera Kulkarni"}

    def model(*_, **__):
        slot = rng.choice(slots)
        clock = f"{int(slot[13:15]) % 12 or 12}:{slot[15:]} {'AM' if slot[13:15] < '12' else 'PM'}"
        day = "Monday" if slot[4:12] == "20261228" else "Tuesday"
        return function_reply(book(slot) if rng.random() < .35 else tell(f"{names[slot[:3]]} is free on {day} at {clock}. Would that work?", slot))

    talk = Talk(repo, docs)
    talk.engine.generate.side_effect = model
    reply = await talk.say("I have bone pain. Can I come on Monday?")
    refused, low, high = set(), 0, 1440
    for _ in range(rng.randint(2, 5)):
        if rng.random() < .35:
            words, low, high = rng.choice(HOURS_SAID)
        elif said := clocks(reply):
            words = rng.choice(REFUSALS)
            words = words.format(" or ".join(sorted(f"{int(time[:2]) % 12 or 12}:{time[3:]} {'AM' if time < '12' else 'PM'}" for time in said)))
            refused |= said
        else:
            words = "What else is free?"
        reply = await talk.say(words)
        wrong = {time for time in clocks(reply) if time in refused or not low <= int(time[:2]) * 60 + int(time[3:]) <= high}
        if "The closest I have" not in reply and "isn't free" not in reply:
            assert not wrong, (words, sorted(refused), low, high, talk.log)
        assert not clocks(reply) & refused, (words, sorted(refused), talk.log)
        assert not talk.booked(), talk.log
    pending = talk.engine.snapshot()["pending"]
    await talk.say("Yes")
    if booked := talk.booked():
        assert pending and booked == [pending["slot"]["id"]] and f"{booked[0][13:15]}:{booked[0][15:]}" not in refused, talk.log
    return talk


@pytest.mark.parametrize("seed", range(150))
def test_a_careless_model_never_brings_back_a_refused_time(phone, seed):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    asyncio.run(refusing_call(random.Random(seed), repo, docs))


def test_a_readback_also_keeps_the_hours_and_the_doctor(phone):  # noqa: F811
    """Two finds of the random calls: the model went back to an old 9:00 AM, and read back another doctor's time without asking."""
    talk, replies = run(phone, NINE, book("D05-20261228-1230"), book("D06-20261228-0900"),
                        lines=["I have bone pain. Can I come on Monday?", "What do you have on Monday then", "I prefer after lunch"])
    assert "Meera" in replies[1] and "shall I book" not in replies[1]
    assert "9:00" not in replies[2] and not talk.engine.snapshot()["pending"]


def test_a_refused_day_is_still_not_called_fully_booked(phone):  # noqa: F811
    _, replies = run(phone, NINE, tell("Monday is fully booked. Would another day work?"),
                     lines=["I have bone pain. Can I come on Monday?", "Monday is not possible for me"])
    assert "fully booked" not in replies[1] and "Monday" not in replies[1]


def test_the_expected_conversation_of_the_brief(phone):  # noqa: F811
    """Nothing with Dr Meera after 10, and Dr Vikram at 11:00. The model keeps pushing 9:00 AM, as it did on the real call."""
    talk, replies = run(
        phone, tell("Dr Meera Kulkarni in Orthopaedics can help. She is free tomorrow at 9:00 AM or 9:30 AM. Which suits you?", "D06-20261225-0900", "D06-20261225-0930"),
        NINE, book("D06-20261228-0900"), book("D06-20261228-0900"), book("D05-20261228-1100"), known=None,
        change=lambda docs: only(docs, "D06-20261228-0900", "D06-20261228-0930", "D05-20261228-1100"),
        lines=["I have bone pain. Could you suggest a specialist?", "Tomorrow doesn't work for me. I prefer Monday.", "Neither 9:00 nor 9:30 works for me.",
               "Anything after 10:00 AM.", "Yes, 11:00 AM works.", "My name is Kishore", "Yes"])
    assert "9:00 AM or 9:30 AM" in replies[1] and all("9:00" not in reply and "9:30" not in reply for reply in replies[2:])
    assert "Dr Vikram Balan, also in Orthopaedics" in replies[3] and "instead?" in replies[3]
    assert "For Kishore" in replies[5] and "Dr Vikram Balan on Monday 28 December 2026 at 11:00 AM" in replies[5]
    assert talk.booked() == ["D05-20261228-1100"] and "booked with" in replies[6] and not any("booked with" in reply for reply in replies[:6])
    for line, reply in zip([entry[0] for entry in talk.log], replies, strict=True):
        print(f"C: {line}\nM: {reply}")


# Two finds of the real Gemini on 24 December 2026.
@pytest.mark.parametrize("words", ("No", "No, I don't want another doctor"))
def test_no_to_another_doctor_is_respected(phone, words):  # noqa: F811
    talk, replies = run(phone, NINE, VIKRAM, tell("The latest on Monday is 1:30 PM with Dr Vikram Balan. Okay?", "D05-20261228-1330"), VIKRAM,
                        change=lambda docs: only(docs, "D06-20261228-0900", "D06-20261228-0930", "D05-20261228-1130", "D05-20261228-1330"),
                        lines=["I have bone pain. Can I come on Monday?", "9 to 10 doesn't work for me", words])
    assert "instead?" in replies[1]
    assert "Vikram" not in replies[2] and "Meera" in replies[2] and "Tuesday" in replies[2] and "9:00" not in replies[2]


def test_the_latest_time_is_compared_for_the_doctor_they_speak_about(phone):  # noqa: F811
    _, replies = run(phone, NINE, tell("Dr Kulkarni has no evening slots on Monday. May I check with another doctor?"),
                     tell("With Dr Kulkarni on Monday, the latest slots are 10:30 AM or 11:00 AM. Would one of those work?", "D06-20261228-1030", "D06-20261228-1100"),
                     lines=["I have bone pain. Can I come on Monday?", "Can you give me an evening appointment?", "No, I don't want another doctor"])
    assert "Vikram" not in replies[2] and "Meera" in replies[2]


def test_an_invented_time_is_replaced_by_a_real_one(phone):  # noqa: F811
    _, replies = run(phone, tell("Dr Meera Kulkarni is available on Monday at 9:00 AM or 9:30 AM. Which time works for you?"),
                     change=lambda docs: close(docs, "D06-20261228"), lines=["I have bone pain. Can I come on Monday?"])
    assert "Dr Vikram Balan in Orthopaedics is free on Monday 28 December at 11:00 AM or 11:30 AM" in replies[0]
