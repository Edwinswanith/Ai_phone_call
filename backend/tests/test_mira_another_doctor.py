"""The call of 28 December 2026, 11:45. The caller wanted a time after 12:30, or another neurology doctor.

Dr Aditi Narang's last time is 12:30, and Dr Siddharth Pillai doesn't come on Tuesdays. The model invented times for him, and the check that
stopped them said "Dr Aditi Narang is free at 12:30" five times instead of telling the caller about Wednesday. A clear yes was lost as well.
"""

from datetime import datetime, timedelta

import pytest

from app.voice.mira_phone_identity import MEDICAL_ADVICE, clean_reply, wants_other_doctor
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, says, tell

DAY = "20261229"
INVENTED = [f"D08-{DAY}-1300", f"D08-{DAY}-1330"]


ONLY = tell("Dr Aditi Narang is free tomorrow at 12:30 PM. Would that work, or what time suits you better?", f"D07-{DAY}-1230")
WEDNESDAY = "D08-20261230-1300"


def neurology(phone, *plans, tuesday=False):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    repo.clock = lambda: datetime.fromisoformat("2026-12-28T11:45:00+05:30").timestamp()
    rows = docs.rows_by_name
    rows["departments"] = [row for row in rows["departments"] if row["id"] != "neurology"] + [{"id": "neurology", "name": "Neurology"}]
    rows["doctors"] = [row for row in rows["doctors"] if row["id"] not in {"D07", "D08"}] + [
        {"id": "D07", "name": "Dr Aditi Narang", "department_id": "neurology", "specialization_id": 1},
        {"id": "D08", "name": "Dr Siddharth Pillai", "department_id": "neurology", "specialization_id": 1}]
    rows["appointment_slots"] = [row for row in rows["appointment_slots"] if row["doctor_id"] not in {"D07", "D08"}]
    for doctor, times in (("D07", ("10:30", "11:00", "11:30", "12:00", "12:30")), ("D08", ("13:00", "13:30"))):
        for day in ("2026-12-29", "2026-12-30"):
            if doctor == "D08" and day == "2026-12-29" and not tuesday:
                continue
            for time in times:
                start = datetime.fromisoformat(f"{day}T{time}:00+05:30")
                rows["appointment_slots"].append({"id": f"{doctor}-{day.replace('-', '')}-{time.replace(':', '')}", "doctor_id": doctor,
                                                  "starts_at": start.isoformat(), "ends_at": (start + timedelta(minutes=30)).isoformat()})
    talk = Talk(repo, docs, *plans)
    talk.engine.ask_when = talk.engine.ask_reason = True
    return talk


OPENING = (tell("I can help with that. Since when have you been having the headache?"),
           tell("I will note the medicines for the doctor. Dr Aditi Narang in neurology can see you. What day and time would you like?"),
           tell("Dr Aditi Narang has slots tomorrow between 10:30 AM and 12:30 PM. What time suits you best?", f"D07-{DAY}-1030", f"D07-{DAY}-1230"),
           tell("Dr Aditi Narang has no slots after 12:30 PM tomorrow. Would you like to see another doctor in neurology, or pick another day?"))
START = ("So I want to book an appointment for a headache.", "Past a couple of days, I have an headache. But, also, I take some medicine also.",
         "Like, I would like to visit a doctor on tomorrow, Tuesday.",
         "after 12:30PM, there is any slot is available. Because I am not available before 12:30. So I would consider after 12:30, it works for me.")


@pytest.mark.parametrize("line, answer", [
    ("So that is mainly another neurology doctor available in your hospital.", "Dr Siddharth Pillai in neurology has slots tomorrow at 1:00 PM and 1:30 PM. Which one would you prefer?"),
    ("So... But I would like to visit after 12:30. So there is any additional doctor available for... In my case.", "Dr Siddharth Pillai is available tomorrow at 1:00 PM and 1:30 PM. Would 1:00 PM work for you?"),
    ("So I don't have appointment before 12:30, so I would like to visit after 12:30. So there is a unit also available after 12:30.", "Dr Siddharth Pillai has slots at 1:00 PM and 1:30 PM tomorrow. Which time would you like?"),
    ("I don't have a I don't have a time before 12:30, Narang. So why would you say that again, repeat, and again? I would like to reach it after 12:30PM. So there is any doctor "
     "available. Suppose Aditi Narang not available at... After 12:30, So could you suggest me any another doctor",
     "Dr Siddharth Pillai is available tomorrow after 12:30 PM, at 1:00 PM and 1:30 PM. Would 1:00 PM suit you?"),
    ("Yes, another doctor.", "Dr Siddharth Pillai is free tomorrow at 1:00 PM or 1:30 PM. Which one suits you?"),
    ("Yes please", "Dr Siddharth Pillai is free tomorrow at 1:00 PM or 1:30 PM. Which one suits you?"),
])
def test_the_other_doctor_is_offered_with_real_times(phone, line, answer):  # noqa: F811
    talk = neurology(phone, *OPENING, tell(answer, *INVENTED), book(WEDNESDAY))
    replies = says(talk, *START, line, "Wednesday 1 PM is fine", "Yes")
    assert "Siddharth Pillai" in replies[4] and "no open time after 12:30 PM tomorrow" in replies[4], talk.log
    assert "Wednesday 30 December at 1:00 PM or 1:30 PM" in replies[4] and "Dr Aditi Narang is free tomorrow" in replies[4], talk.log
    assert talk.booked() == [WEDNESDAY], talk.log


def test_the_other_doctor_on_the_same_day_comes_first(phone):  # noqa: F811
    talk = neurology(phone, *OPENING, tell("Dr Siddharth Pillai is free tomorrow at 1:00 PM or 1:30 PM. Which one suits you?", *INVENTED), tuesday=True)
    replies = says(talk, *START, "Is another neurology doctor available?", "1 PM is fine", "Yes")
    assert "Siddharth Pillai" in replies[4] and "1:00 PM" in replies[4] and "Aditi" not in replies[4]
    assert talk.booked() == [INVENTED[0]], talk.log


def test_nothing_is_said_twice_when_the_model_keeps_inventing(phone):  # noqa: F811
    wrong = tell("Dr Siddharth Pillai has slots tomorrow at 1:00 PM and 1:30 PM. Which one would you prefer?", *INVENTED)
    talk = neurology(phone, *OPENING, *[wrong] * 4)
    replies = says(talk, *START, *["I would like to visit after 12:30."] * 4)
    assert all(a != b for a, b in zip(replies, replies[1:])), talk.log
    assert "Siddharth Pillai" in replies[4] and not talk.booked()


@pytest.mark.parametrize("yes", ["Okay. Yeah. Okay. That works for me.", "Yes. Yes. Book it. Book it.", "Yeah. Book a appointment.", "Yes"])
@pytest.mark.parametrize("cut", [False, True])
def test_a_yes_to_the_only_offer_leads_to_the_booking(phone, yes, cut):  # noqa: F811
    talk = neurology(phone, *OPENING, ONLY, book(INVENTED[0]), book(INVENTED[0]))

    async def call():
        for line in (*START, "What is the last time with her?"):
            await talk.say(line)
        talk.engine.heard_replies |= {talk.engine.last_reply} if cut else set()
        assert talk.log[-1][1].startswith("Dr Aditi Narang is free tomorrow"), talk.log
        question = await talk.say(yes, interrupts=cut)
        assert talk.engine.snapshot()["pending"] and "12:30 PM" in question, talk.log
        await talk.say("Yes")
        return talk.booked()

    import asyncio
    assert asyncio.run(call()) == [f"D07-{DAY}-1230"], talk.log


def test_yes_but_lets_them_go_on(phone):  # noqa: F811
    talk = neurology(phone, *OPENING, ONLY)
    replies = says(talk, *START, "What is the last time with her?", "Yes. But", "Okay book it", "Yes")
    assert replies[5] == "Yes, please go on." and talk.booked() == [f"D07-{DAY}-1230"], talk.log


def test_the_model_is_told_when_a_doctor_is_away(phone):  # noqa: F811
    talk = neurology(phone, tell("Hello"))
    line = next(line for line in talk.engine.config.system_instruction.splitlines() if "Siddharth Pillai" in line)
    assert "no open time on" in line and "Tue 20261229" in line


@pytest.mark.parametrize("words, other", [
    ("is any other neurology doctor available", True), ("any additional doctor available", True), ("suggest me any another doctor", True),
    ("someone else please", True), ("another neurologist", True), ("any other time with the doctor", False), ("i don't want another doctor", False),
    ("another appointment with this doctor", False), ("a different time for the doctor", False),
])
def test_another_doctor_in_many_words(words, other):
    assert wants_other_doctor(words) is other


def test_is_paracetamol_okay_is_a_medical_question():
    assert MEDICAL_ADVICE.search(clean_reply("So I take a paracetamol. So is that okay for the?"))
    assert not MEDICAL_ADVICE.search(clean_reply("I take paracetamol. Tomorrow at 10, is that okay?"))
