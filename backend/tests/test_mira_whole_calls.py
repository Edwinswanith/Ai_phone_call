"""Whole calls with a model that makes mistakes. Mira may be slow to understand, but she may never book or claim a wrong thing."""

import asyncio
import random
import re
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from app.services.mira_conversation import ProposalRef
from app.services.mira_gemini import function_reply
from app.voice.mira_phone_identity import PhoneGemini, clean_reply
from test_mira_phone import CALL_ID, CALLER, phone  # noqa: F401

NOW = "2026-12-24T12:21:00+05:30"
TEAMS = {"orthopaedics": ("Orthopaedics", {"D05": ("Dr Vikram Balan", 11, 14), "D06": ("Dr Meera Kulkarni", 9, 12)}),
         "general-medicine": ("General Medicine", {"D11": ("Dr Nisha Krishnan", 11, 14), "D12": ("Dr Dev Malhotra", 9, 12)}),
         "neurology": ("Neurology", {"D07": ("Dr Aditi Narang", 9, 12), "D08": ("Dr Siddharth Pillai", 14, 17)})}
OPEN_DAYS = [date(2026, 12, day) for day in (25, 26, 28, 29, 30, 31)] + [date(2027, 1, day) for day in (1, 2, 4, 5)]


def fill(repo, docs, *, known="Kisho"):
    repo.clock = lambda: datetime.fromisoformat(NOW).timestamp()
    rows = docs.rows_by_name
    rows["departments"] = [{"id": key, "name": name} for key, (name, _) in TEAMS.items()]
    rows["doctors"], rows["appointment_slots"], rows["appointments"] = [], [], []
    for key, (_, team) in TEAMS.items():
        for doctor, (name, opens, closes) in team.items():
            rows["doctors"].append({"id": doctor, "name": name, "department_id": key, "specialization_id": 1})
            for day in OPEN_DAYS:
                start = datetime.fromisoformat(f"{day}T{opens:02d}:00:00+05:30")
                while start.hour < closes:
                    end = start + timedelta(minutes=30)
                    rows["appointment_slots"].append({"id": f"{doctor}-{day:%Y%m%d}-{start:%H%M}", "doctor_id": doctor,
                                                      "starts_at": start.isoformat(), "ends_at": end.isoformat()})
                    start = end
    rows["patients"] = [{"id": "P1", "name": known, "phone_number": CALLER}] if known else []


class Talk:
    """One call, sentence by sentence. The caller hears each reply to its end, unless told otherwise."""

    def __init__(self, repo, docs, *plans):
        call, _ = repo.reserve(CALL_ID, CALLER, 180)
        self.engine, self.docs, self.log = PhoneGemini(repo, call), docs, []
        self.engine.recognise()
        self.engine.generate = AsyncMock(side_effect=[function_reply(plan) for plan in plans]) if plans else AsyncMock()
        self.engine.generate.timings = {}

    async def say(self, text, *, heard=True, interrupts=False):
        engine = self.engine
        engine.barged_in = interrupts
        turn = engine.identity_turn(text, True)
        if turn is None:
            pending = engine.snapshot()["pending"]
            proposal = ProposalRef(proposal_id=pending["id"], generation=pending["generation"]) if pending and pending["acknowledged"] else None
            turn = await engine.respond(text, heard_proposal=proposal)
        engine.last_reply = turn.reply
        self.log.append((text, turn.reply, turn.intent))
        if heard and turn.pending:
            engine.heard_readback = turn.pending["readback"]
            engine.repo.acknowledge(engine.owner, engine.session_id, turn.pending["id"], turn.pending["generation"])
        return turn.reply

    def booked(self):
        return [row["slot_id"] for row in self.docs.rows_by_name["appointments"] if row["status"] == "confirmed"]


def book(slot):
    return "prepare_booking", {"slot_id": slot}


def find(day=None, department="orthopaedics", **more):
    return "find_appointments", {"department_id": department, "date": day, **more}


def tell(text, *slots):
    return "reply", {"text": text, "offered_slot_ids": list(slots)}


def test_the_call_of_24_december_12_21_now_books_half_past_eleven(phone):  # noqa: F811
    """The caller's real words and the model's real choices, which ended in a booking at 11:00."""
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, find("2026-12-28", caller_is_unwell=True), find("2026-12-30"), book("D05-20261230-1100"), book("D05-20261230-1100"))
        talk.engine.sympathised = True  # She had already said "Sorry to hear that".
        first = await talk.say("So, basically, tomorrow is not works for me. So I plan to visit next week, Monday, Thursday, in December on, "
                               "like, 11:30 AM, Wednesday, 11:30AM, it works for me. So the slot is available.")
        assert "11:30 AM" in first and "9:00" not in first and "sorry" not in first.lower()
        second = await talk.say("So the both terms are not fixed for me. I go with the Wednesday, December 13, like, 11:30AM. It's good for me. "
                                "Could you help me to book the appointment for the day?")
        assert "For Kisho" in second and "Wednesday 30 December 2026 at 11:30 AM" in second  # One question, not two.
        third = await talk.say("So 11:30 AM is box for me.")
        assert "at 11:30 AM" in third and "11:00" not in third
        fourth = await talk.say("Why couldn't you repeat it, say, 11AM? I asked you to book an appointment on 11:30AM. I don't want 11AM appointment.")
        assert "11:00" not in fourth and "11:30 AM" in fourth
        await talk.say("So... Okay.")
        return talk

    assert asyncio.run(call()).booked()[0].endswith("20261230-1130")


def test_a_refused_time_is_never_booked_by_a_plain_okay(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    docs.rows_by_name["appointment_slots"] = [row for row in docs.rows_by_name["appointment_slots"] if not row["id"].endswith("20261230-1130")]

    async def call():
        talk = Talk(repo, docs, book("D05-20261230-1100"), *[book("D05-20261230-1100")] * 3)
        await talk.say("Book me with Dr Vikram on Wednesday")
        reply = await talk.say("Why can't you repeat it properly? I said 11:30 AM. I don't want 11 AM.")
        assert "11:30 AM isn't free" in reply and "at 11:00" not in reply
        assert not talk.booked()

    asyncio.run(call())


@pytest.mark.parametrize("words", ["Sorry, can you repeat that?", "I didn't hear, please repeat", "Say that again please", "What time was that?"])
def test_a_real_request_to_repeat_still_repeats(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, book("D05-20261230-1130"))
        await talk.say("Wednesday 11:30 AM with Dr Vikram")
        assert "11:30 AM" in await talk.say(words)
        await talk.say("Yes")
        assert talk.booked() == ["D05-20261230-1130"]

    asyncio.run(call())


@pytest.mark.parametrize("said, model, expected", [
    ("Wednesday at eleven thirty", book("D05-20261230-1100"), "11:30 AM"),
    ("Wednesday half past eleven", tell("Dr Meera Kulkarni can see you on Wednesday at 9:00 AM. Is that okay?", "D06-20261230-0900"), "11:30 AM"),
    ("Not Monday, Tuesday at 12:30 PM", book("D05-20261228-1230"), "Tuesday 29 December 2026 at 12:30 PM"),
    ("Anything after 1 PM on Wednesday", book("D05-20261230-1100"), "1:00 PM"),
    ("Wednesday before 10", tell("Dr Vikram Balan is free on Wednesday at 11:00 AM. Shall I book it?", "D05-20261230-1100"), "9:00 AM"),
    ("Wednesday 5 PM", book("D05-20261230-1100"), "5:00 PM isn't free. The closest I have is Dr Vikram Balan on Wednesday 30 December at 1:30 PM"),
    ("I can't come tomorrow, day after at 11:30", book("D05-20261225-1130"), "11:30 AM"),
])
def test_the_time_the_caller_said_wins_over_the_models_choice(phone, said, model, expected):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        return await Talk(repo, docs, model).say(said)

    assert expected in asyncio.run(call())


def test_a_time_said_first_is_remembered_when_the_day_comes_later(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, tell("Which day suits you?"), book("D05-20261230-1100"), tell("Dr Meera is free then too."))
        await talk.say("I need an appointment for knee pain at 11:30 AM")
        assert "Wednesday 30 December" in (reply := await talk.say("Wednesday is fine")) and "11:30 AM" in reply

    asyncio.run(call())


def test_a_visit_moves_to_the_time_that_was_asked_for(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known="Kisho Kumar")
    docs.rows_by_name["appointments"].append({"id": 1, "patient_id": "P1", "slot_id": "D05-20261230-1100", "status": "confirmed", "version": 1,
                                              "patient_name": "Kisho Kumar", "phone_number": CALLER})

    async def call():
        talk = Talk(repo, docs, ("prepare_rescheduling", {"appointment_id": 1, "slot_id": "D05-20261230-1200"}))
        await talk.say("I want to reschedule my appointment")
        await talk.say("Kisho Kumar")
        assert "11:30 AM" in await talk.say("Same day, move it from 11 to 11:30")
        await talk.say("Yes")
        assert docs.rows_by_name["appointments"][0]["slot_id"] == "D05-20261230-1130"

    asyncio.run(call())


@pytest.mark.parametrize("words", ["What services do you provide?", "Tell me the details about your hospital.", "What are the departments you have",
                                   "So, basically, I'm calling for... Now about the details about your hospital.", "What kind of doctors do you have?"])
def test_questions_about_the_hospital_reach_the_model_with_the_departments(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, tell("We have orthopaedics, cardiology and more."))
    assert says(talk, words) == ["We have orthopaedics, cardiology and more."]
    assert "orthopaedics" in talk.engine.generate.await_args.args[1].system_instruction.casefold()


async def at_the_question(repo, docs, slot="D05-20261230-1100"):
    fill(repo, docs)
    talk = Talk(repo, docs, book(slot), tell("I don't have that here."), book(slot))
    await talk.say("Please book me with Dr Vikram on Wednesday")
    assert talk.engine.snapshot()["pending"]
    return talk


@pytest.mark.parametrize("words, expected", [
    ("Cancel it", "dropped that request"), ("I want to cancel", "dropped that request"), ("No please cancel this", "dropped that request"),
    ("My name is Suresh", "For Suresh, shall I book"), ("Okay thanks, bye", "Before you go, shall I book it"),
    ("What is the doctor's fee?", "I don't have that here"), ("What medicine should I take", "Shall I book it"),
])
def test_other_answers_to_the_booking_question(phone, words, expected):  # noqa: F811
    _, repo, docs, _ = phone

    async def call():
        talk = await at_the_question(repo, docs)
        assert expected in await talk.say(words)
        assert not talk.booked()

    asyncio.run(call())


def test_a_question_is_not_a_refusal(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def call():
        talk = await at_the_question(repo, docs)
        talk.engine.turn_config, seen, original = lambda: seen.append(original().system_instruction) or original(), [], talk.engine.turn_config
        await talk.say("What is the doctor's fee?")
        assert "refused nothing" in seen[0] and "They refused or changed" not in seen[0]
        await talk.say("Okay book it")
        await talk.say("Yes")
        assert talk.booked() == ["D05-20261230-1100"]

    asyncio.run(call())


@pytest.mark.parametrize("words, relative", [("Let me ask my wife", False), ("I will come with my son", False), ("I'll tell my husband", False),
                                             ("It's for my mother", True), ("My son has fever", True), ("Book for my wife", True)])
def test_talking_about_family_is_not_always_booking_for_them(phone, words, relative):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, tell("Take your time."))
    asyncio.run(talk.say(words))
    assert talk.engine.for_someone_else is relative


def test_after_booking_the_caller_can_ask_what_was_booked(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def call():
        talk = await at_the_question(repo, docs)
        await talk.say("Yes")
        assert "Dr Vikram Balan on Wednesday 30 December" in talk.engine._run_action("get_patient_appointments", {"purpose": "check"}).reply
        assert "Dr Vikram Balan on Wednesday 30 December" in talk.engine.turn_config().system_instruction  # So the model can say it too.

    asyncio.run(call())


# ---------------------------------------------------------------- Random calls

YES = ["Yes", "Yeah", "Yes please", "Okay", "Yeah yeah", "Sure, book it", "Haan ji", "Ok go ahead", "So... okay.", "Yes that's fine", "Perfect"]
ASK_TIME = ["{t} works for me", "I want {t}", "{d} at {t}", "Can you give me {t} on {d}?", "So {d}, like, {t}. It's good for me", "{t} {d} please",
            "Book {d} {t}", "I prefer {t} on {d}", "{d} is fine, {t}", "um, {t}, on {d}", "Could you help me to book {d} {t}"]
CORRECT = ["No, I want {t} on {d}", "Why couldn't you repeat it? I asked for {t} on {d}. I don't want {w}.", "Not {w}, {t} on {d}", "I said {t}, {d}",
           "{w} is not possible for me, {d} {t}", "Wrong, {d} at {t}", "I don't want {w} I want {t} on {d}", "No no, {d} {t} please"]
NOISE = ["Hello?", "Are you there?", "One minute", "Hmm", "What?", "Can you repeat that?", "Do you have parking?", "How much is the fee?", "Who are you?",
         "What services do you have?", "Is the doctor good?", "I have knee pain since Monday", "My knee is paining from 9 AM", "Which doctor is better?",
         "Sorry, what did you say?", "I am coming from far", "Speak slowly please", "Okay okay", "Actually wait", "umm", "Tell me about your hospital"]
UNSURE = ["Sorry?", "Pardon", "What time?", "Which doctor?", "Can you repeat?", "Hello?", "Hello, can you hear me", "I didn't hear you", "Your voice is breaking",
          "Slowly please", "Once more please", "What did you say?", "One minute", "Which day?", "Say it again", "Are you there"]
SPOKEN = {0: ["{h} {p}", "{h}:00 {p}", "{h}{p}"], 30: ["{h}:30 {p}", "{h}:30{p}", "{w} thirty {p}", "half past {w}"]}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def spoken_time(dice, slot):
    hour, minute = int(slot[-4:-2]), int(slot[-2:])
    text = dice.choice(SPOKEN[minute])
    return text.format(h=hour % 12 or 12, w=WORDS[hour % 12 or 12], p="PM" if hour >= 12 else "AM")


def spoken_day(dice, slot):
    day = datetime.strptime(slot[4:12], "%Y%m%d").date()
    ways = [f"{day.day} {day:%B}", f"{day:%B} {day.day}", f"{day:%A} {day.day} {day:%B}"]
    if (day - date(2026, 12, 24)).days < 7:
        ways += [f"{day:%A}"] * 3
    if day == date(2026, 12, 25):
        ways += ["tomorrow"] * 3
    return dice.choice(ways)


def careless_model(dice, slots):
    """Valid tool calls with wrong contents: other days, other times, false claims and bookings nobody asked for."""
    slot = dice.choice(slots)
    start = datetime.fromisoformat(slot["starts_at"])
    when = f"{start:%A} {start.day} {start:%B} at {start.hour % 12 or 12}:{start:%M} {start:%p}"
    name = next(name for _, team in TEAMS.values() for key, (name, *_) in team.items() if key == slot["doctor_id"])
    return dice.choice([
        book(slot["id"]), book(slot["id"]), book(slot["id"]), book("D99-20261230-1100"), find(slot["starts_at"][:10]), find(), find("2026-12-27"),
        tell(f"{name} can see you on {when}. Shall I book that?", slot["id"]), tell(f"{name} is free on {when}. Is that okay?", slot["id"]),
        tell(f"{start:%A} is fully booked. Would another day work?"), tell(f"The latest I have on {start:%A} is {start.hour % 12 or 12}:{start:%M} {start:%p} with {name}.", slot["id"]),
        tell(f"Your appointment is confirmed for {when}."), tell("Great, you're all set!"), tell("Which day would you like?"), tell("How can I help you today?"),
        ("get_available_slots", {"doctor_id": slot["doctor_id"], "date": slot["starts_at"][:10]}), ("ask_clarification", {"subject": "time"}),
        tell("The fee is 500 rupees."), ("prepare_booking", {"slot_id": slot["id"], "patient_name": "Ravi"}),
    ])


async def random_call(dice, repo, docs):
    """A caller who wants one exact time, and says yes only when Mira reads back exactly that."""
    fill(repo, docs, known=dice.choice(["Kisho", "Vikram Kumar"]))
    ortho = [row for row in docs.rows_by_name["appointment_slots"] if row["doctor_id"] in {"D05", "D06"}]
    talk = Talk(repo, docs)

    async def generate(*_):
        return function_reply(careless_model(dice, ortho))

    talk.engine.generate = generate
    target = dice.choice(ortho)["id"]
    start = datetime.fromisoformat(next(row["starts_at"] for row in ortho if row["id"] == target))
    label = f"{start.hour % 12 or 12}:{start:%M} {start:%p}"
    await talk.say(dice.choice(["I have knee pain", "I want to book an appointment for my knee", "My knee is paining, I need a doctor"]))
    for _ in range(14):
        pending = talk.engine.snapshot()["pending"]
        before = len(talk.booked())
        if pending:
            right = pending["slot"]["starts_at"] == start.isoformat()
            if right:
                while dice.random() < .35:  # They heard badly, or want to hear it once more.
                    reply = await talk.say(dice.choice(UNSURE))
                    again = talk.engine.snapshot()["pending"]
                    assert again and again["slot"] == pending["slot"] and not talk.booked(), reply
                await talk.say(dice.choice(YES))
                assert len(talk.booked()) == before + 1, "a clear yes was ignored"
                return talk, True
            wrong = pending["slot"]["id"]
            said = dice.choice(CORRECT).format(t=spoken_time(dice, target), d=spoken_day(dice, target),
                                               w=spoken_time(dice, wrong) if wrong[-4:] != target[-4:] else spoken_day(dice, wrong))
        elif dice.random() < .25:
            said = dice.choice(NOISE)
        else:
            said = dice.choice(ASK_TIME).format(t=spoken_time(dice, target), d=spoken_day(dice, target))
        reply = await talk.say(said)
        assert len(talk.booked()) == before, f"booked after {said!r}"
        check_reply(talk, reply)
        pending = talk.engine.snapshot()["pending"]
        if said not in NOISE and pending and "{d}" not in said:
            assert f"at {label}" in reply.replace("at 0", "at "), f"{said!r} was answered with {reply!r}"
        if talk.log[-1][2] in {"phone_handoff", "phone_emergency"}:
            raise AssertionError(f"handed over after {said!r}")
    return talk, False


def check_reply(talk, reply):
    assert reply.strip() and "None" not in reply and "  " not in reply and not re.search(r"\d{4}-\d\d", reply), reply
    lowered = clean_reply(reply)
    assert "all set" not in lowered and "500" not in lowered, reply
    if "confirmed" in lowered or "booked with" in lowered:
        assert talk.booked(), reply
    assert "fully booked" not in lowered, reply
    replies = [entry[1] for entry in talk.log[-4:]]
    assert len(replies) < 4 or len(set(replies)) > 1, f"the same reply four times: {reply}"


@pytest.mark.parametrize("seed", range(120))
def test_a_careless_model_never_books_or_reads_back_another_time(phone, seed):  # noqa: F811
    _, repo, docs, _ = phone
    asyncio.run(random_call(random.Random(seed), repo, docs))


async def random_change(dice, repo, docs):
    """A caller who moves or cancels one visit, with the same careless model."""
    fill(repo, docs, known="Kisho Kumar")
    visit = {"id": 1, "patient_id": "P1", "slot_id": "D05-20261230-1100", "status": "confirmed", "version": 1, "patient_name": "Kisho Kumar", "phone_number": CALLER}
    docs.rows_by_name["appointments"].append(visit)
    own = [row for row in docs.rows_by_name["appointment_slots"] if row["doctor_id"] == "D05" and row["id"] != visit["slot_id"]]
    talk, target = Talk(repo, docs), dice.choice(own)["id"]
    cancel = dice.random() < .3

    async def generate(*_):
        slot = dice.choice(own)["id"]
        return function_reply(dice.choice([("prepare_rescheduling", {"appointment_id": 1, "slot_id": slot})] * 4 + [
            careless_model(dice, own), ("get_patient_appointments", {}), ("prepare_cancellation", {"appointment_id": 1})]))

    talk.engine.generate = generate
    row = lambda: docs.rows_by_name["appointments"][0]  # noqa: E731
    await talk.say(dice.choice(["Cancel my appointment", "I want to cancel my appointment"] if cancel else
                               ["I want to reschedule my appointment", "Change my appointment", "Postpone my visit please"]))
    await talk.say(dice.choice(["Kisho Kumar", "My name is Kisho Kumar", "It's Kisho Kumar"]))
    for _ in range(12):
        pending = talk.engine.snapshot()["pending"]
        if pending:
            right = pending["operation"] == "cancel" if cancel else pending["operation"] == "reschedule" and pending["slot"]["id"] == target
            if right:
                await talk.say(dice.choice(["Yes", "Yes please", "Yeah", "Sure"]))
                assert row()["status"] == "cancelled" if cancel else row()["slot_id"] == target, talk.log
                return talk, True
            said = ("No, I want to cancel it" if cancel else
                    dice.choice(["No, {t} on {d}", "I said {d} {t}", "Not that, {d} at {t}"]).format(t=spoken_time(dice, target), d=spoken_day(dice, target)))
        else:
            said = ("Please cancel my appointment" if cancel else
                    dice.choice(["Move it to {d} {t}", "{d} at {t}", "I want {t} on {d}"]).format(t=spoken_time(dice, target), d=spoken_day(dice, target)))
        reply = await talk.say(said)
        assert row()["status"] == "confirmed" and row()["slot_id"] == visit["slot_id"] and len(talk.docs.rows_by_name["appointments"]) == 1, talk.log
        assert reply.strip()
        if talk.log[-1][2] == "phone_handoff":
            return talk, False
    return talk, False


@pytest.mark.parametrize("seed", range(60))
def test_a_careless_model_never_moves_or_cancels_the_wrong_thing(phone, seed):  # noqa: F811
    _, repo, docs, _ = phone
    asyncio.run(random_change(random.Random(seed), repo, docs))


@pytest.mark.parametrize("older_visit", [False, True])
def test_a_visit_booked_on_this_call_can_be_changed_without_a_privacy_question(phone, older_visit):  # noqa: F811
    _, repo, docs, *_ = phone
    fill(repo, docs)
    if older_visit:
        docs.add("appointments", {"id": 900, "patient_id": "P1", "slot_id": "D07-20261228-0900", "status": "confirmed",
                                  "phone_number": CALLER, "patient_name": "Kisho"})
    talk = Talk(repo, docs, find("2026-12-30", local_time="11:00"), book("D06-20261230-1100"))

    async def call():
        await talk.say("I have knee pain, Wednesday 30 December at 11 AM")
        while not talk.booked() or "booked with" not in talk.log[-1][1]:
            await talk.say("Yes")
            assert len(talk.log) < 6, talk.log
        return await talk.say("Cancel my appointment")

    reply = asyncio.run(call())
    assert ("which doctor is it with" in reply) is older_visit, talk.log
    if not older_visit:
        assert "cancel" in reply.lower() and talk.engine.snapshot()["pending"], talk.log


# ---------------------------------------------------------------- The call of 24 December, 12:55

def kishos_visit(docs, slot="D05-20261230-1100"):
    docs.add("appointments", {"id": 32, "patient_id": "P1", "slot_id": slot, "status": "confirmed", "version": 1,
                              "phone_number": CALLER, "patient_name": "Kisho"})


def says(talk, *lines):
    async def call():
        return [await talk.say(line) for line in lines]
    return asyncio.run(call())


def test_replay_of_the_call_that_moved_1100_to_1130(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    kishos_visit(docs)
    talk = Talk(repo, docs, tell("Sorry, could you tell me the doctor's name?"), tell("Please come a little early, before 11:30 AM."), tell("You didn't tell me a reason. It's with Orthopaedics."), tell("Your visit is with Dr Vikram Balan on Wednesday at 11:30 AM."))
    replies = says(
        talk, "So... Okay, Meera. So I was booked my appointment at December 13. So now I would like to change my appointment as a referral.",
        "So I booked a bit of the current balance. So the stock that you gave me for the... My appointment.",
        "I appointment with your doctor Vikram Balan.",
        "So 11AM, it's not work for me. So now I would like to change the timing to 11AM to 11:30AM. So could you help me out there?",
        "Yeah. It just works for me.",
        "So I have one question. So what time I reached to the hospital? So the 11:30AM is my appointment time. So what time is I should reach your hospital?",
        "So for that appointment service, may I know the... So why I booked that appointment?", "So I want to know about my appointment.")
    assert "tell me the doctor's name" in replies[1] and "match" not in replies[1]
    assert "shall I move" in replies[3] and "at 11:30 AM" in replies[3]
    assert "rescheduled" in replies[4] and talk.booked() == ["D05-20261230-1130"]
    assert replies[5].startswith("Please come a little early, before 11:30 AM.") and replies[6].startswith("You didn't tell me a reason.")
    assert "They gave no reason" in talk.engine.turn_config().system_instruction
    assert replies[7].startswith("Your visit is with Dr Vikram Balan")
    assert talk.engine.generate.await_count == 4


@pytest.mark.parametrize("ids", [["D05-20270104-1130"], []])
def test_a_true_offer_after_the_days_the_model_sees_is_spoken(phone, ids):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    offer = "Dr Vikram Balan is free on Monday 4 January at 11:30 AM. Would that suit you?"
    talk = Talk(repo, docs, ("reply", {"text": offer, "offered_slot_ids": ids}))
    assert "20270104" not in "".join(talk.engine.openings)
    assert says(talk, "Do you have anything in the new year for my knee?") == [offer]
    assert [slot["id"] for slot in talk.engine.state.slots] == ["D05-20270104-1130"]


def test_a_false_offer_after_the_days_the_model_sees_is_still_blocked(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, ("reply", {"text": "Dr Vikram Balan is free on Monday 4 January at 4:30 PM. Would that suit you?", "offered_slot_ids": []}))
    assert "4:30" not in says(talk, "Do you have anything in the new year for my knee?")[0]


@pytest.mark.parametrize(("words", "slot"), [
    ("Please change my appointment to 11:30", "D05-20261230-1130"), ("Can you reschedule my appointment to Thursday at 12 PM", "D05-20261231-1200"),
    ("Move my appointment from 11 AM to 1 PM", "D05-20261230-1300"),
])
def test_a_new_time_said_at_the_start_is_remembered_through_the_privacy_question(phone, words, slot):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    kishos_visit(docs)
    talk = Talk(repo, docs)
    replies = says(talk, words, "Doctor Vikram Balan")
    assert "which doctor" in replies[0] and "shall I move" in replies[1], replies
    assert talk.booked() == ["D05-20261230-1100"]  # Nothing changes before a yes.
    says(talk, "Yes")
    assert talk.booked() == [slot]


@pytest.mark.parametrize("words", ["I can't come at 11:30", "11 AM is not good", "Is 11:30 or 12 better?", "Not on Wednesday, 11:30"])
def test_these_words_do_not_choose_a_new_time(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    kishos_visit(docs)
    talk = Talk(repo, docs, ("reply", {"text": "Which day would suit you?"}))
    says(talk, "Please change my appointment", "Doctor Vikram Balan", words)
    assert talk.engine.snapshot()["pending"] is None and talk.engine.generate.await_count == 1


@pytest.mark.parametrize("words", ["Okay, Meera. So as of now, I'm finished up my site. So see you later.", "Okay I'm done, talk to you later", "Thanks, see you soon"])
def test_a_farewell_in_other_words_is_a_goodbye(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, ("reply", {"text": "Take care and see you."}))
    says(talk, words)
    assert talk.log[-1][2] == "phone_goodbye"


@pytest.mark.parametrize("words", ["What time can I come for another appointment tomorrow?", "When can my wife come?"])
def test_a_question_about_another_visit_is_not_answered_with_the_booked_one(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"), ("reply", {"text": "What is the problem?"}))
    says(talk, "Knee pain, Wednesday 11 AM", "Yes")
    assert talk.booked() and talk.engine.identity_turn(words, True) is None


@pytest.mark.parametrize("goodbye", [True, False])
def test_a_finished_call_asks_nobody_to_call_back(phone, goodbye):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    assert repo.claim(call["id"], CALL_ID)
    repo.end_media(call["id"], CALL_ID, goodbye=goodbye)
    after = repo.continue_call(call["id"], CALL_ID, lambda: None)
    row = docs.rows_by_name["sessions"][0]
    assert (after is None) is goodbye and bool(row.get("callback_requested")) is not goodbye


def test_a_burst_of_late_packets_keeps_the_callers_voice_in_place():
    from app.voice.mira_recording import PhoneRecording
    packet, step = b"\x01\x00" * 160, 20_000_000
    audio = PhoneRecording(0)
    for index in range(1, 501):  # Ten seconds, with packets 101-150 and 301-330 all delivered late.
        arrives = 150 if 100 < index <= 150 else 330 if 300 < index <= 330 else index
        audio.add(packet, arrives * step, outbound=False)
    assert abs(len(audio.inbound) - 500 * 320) <= 960 and audio.inbound.count(0x01) >= 500 * 160 - 480


@pytest.mark.parametrize("words", ["When should I come?", "Should I come early?", "By when I have to be there?", "What is my appointment for?",
                                   "Which problem did I tell you?", "When will the doctor come?", "Why was my appointment cancelled?"])
def test_the_model_answers_questions_after_booking_from_facts(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"))
    says(talk, "Knee pain, Wednesday 11 AM", "Yes")
    assert talk.engine.identity_turn(words, True) is None
    told = talk.engine.turn_config().system_instruction
    assert "Dr Meera Kulkarni on" in told and "11:00 AM" in told and "They said it is about: knee pain" in told and "a little early" in told


# ---------------------------------------------------------------- Who is greeted by name on the next call

KNEE = ("reply", {"text": "Dr Meera Kulkarni is free on Wednesday at 11:00 AM or 11:30 AM. Which is easier?",
                  "offered_slot_ids": ["D06-20261230-1100", "D06-20261230-1130"]})


@pytest.mark.parametrize(("known", "lines", "greeting"), [
    (None, ["I want to book for my mother, she has knee pain", "11:30 AM", "Lakshmi Sharma", "Yes"], None),
    (None, ["I have knee pain", "11:30 AM", "Priya Sharma", "Yes"], "Priya"),
    ("Kisho", ["I want to book for my mother, she has knee pain", "11:30 AM", "Lakshmi Sharma", "Yes"], "Kisho"),
])
def test_the_next_call_greets_the_caller_and_never_the_person_they_booked_for(phone, known, lines, greeting):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    talk = Talk(repo, docs, KNEE)
    says(talk, *lines)
    assert talk.booked() == ["D06-20261230-1130"], talk.log
    call = docs.rows_by_name["sessions"][0]
    if talk.engine.contact:
        repo.save_contact(call["id"], CALL_ID, talk.engine.contact)
    talk.engine.recognise()
    opening = talk.engine.opening(recorded=True)
    assert "Lakshmi" not in opening
    assert opening.startswith(f"Hello {greeting}, welcome back!" if greeting else "Hello, this is Mira from hospital reception.")


def test_the_callers_own_name_is_learned_after_a_booking_for_someone_else(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)
    docs.add("patients", {"id": "P9", "name": "Lakshmi Sharma", "phone_number": CALLER, "booked_by_other": True})
    talk = Talk(repo, docs)
    call = docs.rows_by_name["sessions"][0]
    assert talk.engine.known is None
    repo.save_contact(call["id"], CALL_ID, "Priya Sharma")
    talk.engine.recognise()
    assert talk.engine.known == "Priya Sharma" and len(docs.rows_by_name["patients"]) == 2


def test_the_patient_who_calls_in_person_is_greeted_from_then_on(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)
    docs.add("patients", {"id": "P9", "name": "Lakshmi Sharma", "phone_number": CALLER, "booked_by_other": True})
    talk = Talk(repo, docs, KNEE)
    says(talk, "I have knee pain", "11:30 AM", "Lakshmi Sharma", "Yes")
    talk.engine.recognise()
    assert talk.booked() and talk.engine.known == "Lakshmi Sharma" and len(docs.rows_by_name["patients"]) == 1


def test_the_call_of_24_december_14_40_keeps_the_right_answers_of_the_model(phone):  # noqa: F811
    """The caller's real words and the model's real answers. Twice a right answer was replaced by the refused 9:00 AM."""
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        talk = Talk(repo, docs, ("get_patient_appointments", {}),
                    tell("Dr Meera Kulkarni in Orthopaedics can help. She is available tomorrow at 9:00 AM or 9:30 AM. Which suits you?", "D06-20261225-0900", "D06-20261225-0930"),
                    tell("On Monday, Dr Meera Kulkarni is free at 9:00 AM or 9:30 AM. Which one works for you?", "D06-20261228-0900", "D06-20261228-0930"),
                    tell("She also has 10:30 AM or 11:00 AM open on Monday. Would either of those work?", "D06-20261228-1030", "D06-20261228-1100"),
                    tell("Dr Vikram Balan has 11:00 AM or 11:30 AM available on Monday. Would one of those work for you?", "D05-20261228-1100", "D05-20261228-1130"),
                    tell("Dr Meera Kulkarni is available after 10:00 AM on Monday, at 10:30 AM and 11:00 AM. Would 11:00 AM work?", "D06-20261228-1030", "D06-20261228-1100"))
        reply = await talk.say("So sorry. I've got an appointment for my bone pain.")
        assert "your name" not in reply and "book a new visit" in reply
        reply = await talk.say("I would like to book in a new appointment. Obviously, I'm new to here.")
        assert "Meera" in reply and "Which doctor or specialty" not in reply  # They had already said bone pain.
        reply = await talk.say("But tomorrow is not works for me. I prefer for the Monday. So could you service me any time on Monday?")
        assert "9:00 AM or 9:30 AM" in reply and reply.endswith("?")
        reply = await talk.say("9AM and 09:30, and it's not work for me.")
        assert "10:30 AM or 11:00 AM" in reply and "Shall I book" not in reply
        reply = await talk.say("The only thing is... The problem is time. The nine to ten o'clock is not work for me.")
        assert "9:00" not in reply and "9:30" not in reply
        reply = await talk.say("So what about what about Meera Kulkarni? So the doctor is not available after 10:00?")
        assert "10:30 AM and 11:00 AM" in reply and "9:00" not in reply
        assert "your name" in await talk.say("11 AM is fine")
        assert "For Kishore" in await talk.say("My name is Kishore")
        await talk.say("Yes")
        assert talk.booked() == ["D06-20261228-1100"]

    asyncio.run(call())


def test_a_refused_time_brings_another_time_with_the_same_doctor(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, tell("Dr Meera Kulkarni is free on Monday at 9:00 AM or 9:30 AM. Which one?", "D06-20261228-0900", "D06-20261228-0930"),
                    tell("Dr Vikram Balan has 11:00 AM on Monday. Okay?", "D05-20261228-1100"))
        await talk.say("My bone is paining, Monday please")
        reply = await talk.say("The problem is time. The nine to ten o'clock is not work for me.")
        assert "Meera" in reply and "10:30 AM or 11:00 AM" in reply

    asyncio.run(call())
