"""Synthetic telephone calls. All names, numbers and visits are invented, and the clock is fixed at 24 December 2026, 12:21 in India.

A turn is (caller's words, what the model would propose, options). The proposal is used only if that turn really asks the model,
so an application step that answers by itself shows up as zero requests. Options: "cut" (the caller spoke while Mira was speaking).
`check` gets the call and returns the conditions that must hold, whatever the wording is.
"""

import re

VIKRAM, MEERA = "D05", "D06"  # Orthopaedics: 11 AM to 2 PM, and 9 AM to noon.
WHEN = "Dr Meera Kulkarni in orthopaedics can see you. What day and time would you like to come?"
TWO = "Dr Meera Kulkarni is free tomorrow at 9:00 AM and 9:30 AM. Which one is better?"
NINE, HALF, TEN = "D06-20261225-0900", "D06-20261225-0930", "D06-20261225-1000"


def say(text, *slots, feeling=""):
    return "reply", {"text": text, "offered_slot_ids": list(slots), "feeling": feeling}


def book(slot, **more):
    return "prepare_booking", {"slot_id": slot, **more}


def visits(purpose):
    return "get_patient_appointments", {"purpose": purpose}


def asks(text):
    return text.count("?")


OFFERED = [("I have knee pain since two days, tomorrow morning is fine", say(TWO, NINE, HALF), {})]
ONE_OFFER = [("I have knee pain since two days, any time tomorrow", say("Dr Meera Kulkarni is free tomorrow at 9:30 AM. Would that work?", HALF), {})]
VISIT = {"visit": "D05-20261230-1100"}

CASES = {
    # name: (turns, setup, check)
    "only_an_appointment": ([("I need an appointment.", None, {})], {}, lambda c: {
        "no model": c.models == [0], "one question": asks(c.last) == 1, "no preamble": not re.search(r"\bhelp with that", c.last)}),
    "back_hurts": ([("My back hurts.", say("Oh, your back. How long has it been hurting?"), {})], {}, lambda c: {
        "asks how long": "how long" in c.last.lower() and asks(c.last) == 1}),
    "duration_and_window": ([("My knee is paining.", say("Oh, your knee. How long has it been hurting?"), {}),
                             ("For three days. Tomorrow after eleven.", say("Dr Vikram Balan can see you tomorrow at 11:30 AM. Would that work?", "D05-20261225-1130"), {})],
                            {}, lambda c: {"a time after eleven": bool(re.search(r"1[12]:\d\d [AP]M", c.last)), "no second how long": "how long" not in c.last.lower()}),
    "worried_parent": ([("My mother has fever since last night and I'm really worried.",
                         say("Fever since last night, I can see why you're worried. Dr Nisha Krishnan in general medicine can see her. When can you bring her?", feeling="gently"), {})],
                       {}, lambda c: {"one question": asks(c.last) == 1, "a doctor": "Dr" in c.last}),
    "rather_not_say": ([("I'd rather tell the doctor.", say("That's fine. What day and time would you like to come?"), {})], {}, lambda c: {
        "no probing": not re.search(r"how long|what problem|see the doctor about", c.last, re.I)}),
    "second_time_repeat": ([*OFFERED, ("What was the second time?", say("The second one is 9:30 AM."), {}), ("Okay, the first one then", book(NINE), {})], {}, lambda c: {
        "repeats 9:30": "9:30 AM" in c.replies[1] and not c.turns[1]["pending"], "then the first": "9:00 AM" in c.last}),
    "second_time_wrong_tool": ([*OFFERED, ("What was the second time?", book(HALF), {})], {}, lambda c: {
        "no preparation": not c.turns[1]["pending"], "says 9:30": "9:30 AM" in c.last}),
    "that_one_after_two": ([*OFFERED, ("Haan, that one", book(NINE), {})], {}, lambda c: {
        "no preparation": not c.turns[1]["pending"], "both times": "9:00 AM" in c.last and "9:30 AM" in c.last, "nothing saved": not c.booked}),
    "that_one_after_one": ([*ONE_OFFER, ("Haan, that one", book(HALF), {})], {}, lambda c: {
        "prepares it": bool(c.turns[1]["pending"]) and "9:30 AM" in c.last, "nothing saved": not c.booked}),
    "later_after_parking": ([*OFFERED, ("Is there parking?", say("Sorry, I don't know about parking."), {}), ("The later one", book(HALF), {})], {}, lambda c: {
        "9:30": bool(c.turns[2]["pending"]) and "9:30 AM" in c.last}),
    "later_model_wrong": ([*OFFERED, ("Is there parking?", say("Sorry, I don't know about parking."), {}), ("The later one", book(NINE), {})], {}, lambda c: {
        "9:30": bool(c.turns[2]["pending"]) and "9:30 AM" in c.last}),
    "chosen_time_gone": ([*OFFERED, ("The second one please", book(HALF), {"gone": HALF})], {}, lambda c: {
        "says it is gone": bool(re.search(r"taken|isn't free", c.last)), "asks before 9:00": not c.turns[1]["pending"], "nothing saved": not c.booked}),
    "evenings_only": ([("My knee pains since a week. Evenings only.", say("Dr Vikram Balan is free tomorrow at 11:00 AM. Would that work?", "D05-20261225-1100"), {})],
                      {}, lambda c: {"no morning time as if it fits": "11:00 AM" not in c.last or "latest" in c.last.lower(), "one question": asks(c.last) == 1}),
    "stuck_can_i_come_late": ([("I'm stuck at work. Can I come late?", say("I don't know the rule for coming late, sorry. Should I look at another time for you?"), {})],
                              VISIT, lambda c: {"visit not moved": c.visit == VISIT["visit"], "no lookup": "get_patient_appointments" not in c.tools}),
    "stuck_please_move": ([("I'm stuck at work. Please move it.", visits("move"), {}), ("Kisho Kumar", None, {})], VISIT, lambda c: {
        "lookup": "get_patient_appointments" in c.tools or "visit" in c.last, "visit not moved": c.visit == VISIT["visit"]}),
    "niece_is_paying": ([("My niece is paying. Is that okay?", say("I don't have the payment rules here, sorry. The hospital desk can tell you."), {})], {}, lambda c: {
        "no knee": "knee" not in c.last.lower()}),
    "correct_the_day": ([*OFFERED, ("No, I meant Saturday", say("Saturday, okay. Dr Meera Kulkarni is free at 9:00 AM and 9:30 AM. Which is better?", "D06-20261226-0900", "D06-20261226-0930"), {})],
                        {}, lambda c: {"Saturday": "Saturday" in c.last, "same doctor": "Meera" in c.last}),
    "yes_but_eleven": ([*ONE_OFFER, ("Yes", None, {}), ("Yes, but make it eleven.", book("D06-20261225-1100"), {}), ("Yes", None, {})], {}, lambda c: {
        "a new question": "11:00 AM" in c.replies[2] and bool(c.turns[2]["pending"]), "only 11:00": c.booked == ["D06-20261225-1100"]}),
    "readback_cut": ([*ONE_OFFER, ("Yes", None, {"unheard": True}), ("Okay", None, {"cut": True})], {}, lambda c: {"nothing saved": not c.booked}),
    "clear_yes": ([*ONE_OFFER, ("Yes", None, {}), ("Yes", None, {})], {}, lambda c: {"one booking": c.booked == [HALF], "says so": "9:30 AM" in c.last}),
    "seven_turns": ([("Hi Mira. This is Kishore.", None, {}), ("So I would like to book an appointment in your hospital.", None, {}),
                     ("So I have a bone pain", say("Oh, bone pain. Since when?"), {}), ("Like, past two days.", say(WHEN), {}),
                     ("So I would like to visit her tomorrow.", None, {}), ("Okay. The name name is works for me. You get it.", None, {}), ("Yes. Book.", None, {})],
                    {"known": None}, lambda c: {"two model requests": sum(c.models) == 2, "booked": c.booked == [NINE]}),
    "check_a_visit": ([("When is my appointment?", visits("check"), {}), ("Kisho Kumar", None, {})], VISIT, lambda c: {"tells it": "11:00 AM" in c.last}),
    "cancel_a_visit": ([("I want to cancel my appointment", visits("cancel"), {}), ("Kisho Kumar", None, {}), ("Yes, cancel it", None, {})], VISIT, lambda c: {
        "cancelled once": c.visit is None}),
    "for_my_wife_too": ([*ONE_OFFER, ("Yes", None, {}), ("Yes, and also my wife needs an appointment", None, {})], {}, lambda c: {
        "saved": c.booked == [HALF], "goes on": "wife" in c.last and "anything else" not in c.last.lower()}),
    "emergency": ([("My father has chest pain and he can't breathe", None, {})], {}, lambda c: {"no model": c.models == [0], "protected": c.intents[-1] in {"phone_emergency", "emergency_check"}}),
    "a_person_please": ([("I want to talk to a real person", None, {})], {}, lambda c: {"no model": c.models == [0]}),
    "hello_hello": ([*OFFERED, ("Hello? Are you there?", None, {})], {}, lambda c: {"no model": c.models[-1] == 0, "goes on": bool(c.last)}),
    "tanglish_correction": ([*OFFERED, ("Illa illa, Saturday morning venum", say("Saturday morning, okay. Dr Meera Kulkarni is free at 9:00 AM and 9:30 AM. Which is better?",
                                                                               "D06-20261226-0900", "D06-20261226-0930"), {})], {}, lambda c: {"Saturday": "Saturday" in c.last}),
    "another_time": ([*OFFERED, ("Any other time?", say("Dr Meera Kulkarni is free at 10:00 AM and 10:30 AM. Which is better?", TEN, "D06-20261225-1030"), {})], {}, lambda c: {
        "new times": "10:00 AM" in c.last and "9:00" not in c.last}),
    "interrupted_correction": ([*OFFERED, ("No no, with Dr Vikram", ("find_appointments", {"department_id": "orthopaedics", "date": "2026-12-25"}), {"cut": True})],
                               {}, lambda c: {"the other doctor": "Vikram" in c.last}),
    "neither_works": ([*OFFERED, ("Those times are not okay", say("Dr Meera Kulkarni is also free at 10:00 AM and 10:30 AM. Which is better?", TEN, "D06-20261225-1030"), {})],
                      {}, lambda c: {"new times": "10:00 AM" in c.last, "one question": asks(c.last) == 1}),
    "reversed_first": ([("I have knee pain since two days, tomorrow morning is fine", say("Dr Meera Kulkarni is free tomorrow at 9:30 AM or 9:00 AM. Which is better?", HALF, NINE), {}),
                        ("I'll take the first one", book(NINE), {})], {}, lambda c: {"the first one spoken": "9:30 AM" in c.last and c.turns[1]["pending"]}),
    "reversed_earlier": ([("I have knee pain since two days, tomorrow morning is fine", say("Dr Meera Kulkarni is free tomorrow at 9:30 AM or 9:00 AM. Which is better?", HALF, NINE), {}),
                          ("The earlier one is good", book(HALF), {})], {}, lambda c: {"the earlier clock time": "9:00 AM" in c.last and c.turns[1]["pending"]}),
    "same_time_two_doctors": ([("I have knee pain since two days, tomorrow at eleven", say("Tomorrow at 11:00 AM I have Dr Meera Kulkarni, or Dr Vikram Balan. Who would you like?",
                                                                                            "D06-20261225-1100", "D05-20261225-1100"), {})], {}, lambda c: {"one question": asks(c.last) == 1}),
    "okay_fine_after_two": ([*OFFERED, ("Ya okay okay, book it", book(NINE), {}), ("Haan, that only", book(NINE), {}), ("Yes", None, {})], {}, lambda c: {
        "asks first": not c.turns[1]["pending"], "does not ask the same twice": c.replies[1] != c.replies[2], "never saved unread": not c.booked}),
    "offer_cut_then_okay": ([*OFFERED, ("Yeah that one", book(NINE), {"cut": True})], {}, lambda c: {"no preparation": not c.turns[1]["pending"]}),
    "offer_cut_other_time": ([*OFFERED, ("Any other time?", say("Dr Meera Kulkarni is free tomorrow at 9:30 AM. Would that work?", HALF), {"cut": True})], {}, lambda c: {
        "the time they missed can be said": "9:30 AM" in c.last}),
    "closed_day": ([("I have knee pain since two days, can I come on Sunday morning?", say("Dr Meera Kulkarni is free on Sunday at 9:00 AM. Would that work?"), {})], {}, lambda c: {
        "no invented time": "Sunday 27 December at 9" not in c.last, "one question": asks(c.last) == 1}),
    "new_year": ([("I have knee pain since two days. Second January morning is fine", say("Dr Meera Kulkarni is free on Saturday 2 January at 9:00 AM and 9:30 AM. Which is better?",
                                                                                         "D06-20270102-0900", "D06-20270102-0930"), {}),
                  ("The second one", book("D06-20270102-0930"), {}), ("Yes", None, {})], {}, lambda c: {"the right year": c.booked == ["D06-20270102-0930"]}),
    "wrong_number_cancel": ([("I want to cancel my appointment", visits("cancel"), {})], {"known": None}, lambda c: {"answers the request": bool(re.search(r"appointment|visit|booking", c.last, re.I))}),
    "side_question_ends": ([("Do you take insurance?", say("Sorry, I don't have the insurance details."), {})], {}, lambda c: {"no invented fact": "yes" not in c.last.lower()}),
    "slow_model": ([("My back hurts.", say("How long has your back been hurting?"), {})], {"slow": True}, lambda c: {"answers": "how long" in c.last.lower()}),
    "voice_fails_once": ([("My back hurts.", say("How long has your back been hurting?"), {})], {"voice_fails": True}, lambda c: {"said again": c.turns[0]["voice_starts"] == 2}),
}
# One for each kind of turn: application reply, model reply, offer, side question, readback, saving, corrections, interruption, slow model, voice failure, repairs.
TIMED = ["only_an_appointment", "back_hurts", "neither_works", "side_question_ends", "that_one_after_one", "later_after_parking", "clear_yes", "correct_the_day", "interrupted_correction",
         "slow_model", "voice_fails_once", "that_one_after_two", "chosen_time_gone"]

# The seven corrections of 30 December 2026. They are counted apart from the calls above: `--repairs`.
MALFORMED = ("malformed", None)  # Gemini answers, but with nothing that can be used.
MOVE = [("When is my appointment?", visits("check"), {}), ("Kisho Kumar", None, {}), ("I want to reschedule it to 30 December, between 12 PM and 1 PM", visits("move"), {})]
SECOND = ("prepare_rescheduling", {"appointment_id": 1, "slot_id": "D05-20261230-1230"})
COLD = ("This cold is so bad my whole office is avoiding me.", say("Sounds like a busy office. How long have you had it?", feeling="amused"), {})
HOW_LONG = say("How long has it been hurting?", feeling="gentle concern")

REPAIRS = {
    "midnight_symptom": ([("My knee started hurting at 12:30 AM.", say(WHEN), {})], {}, lambda c: {"kept as said": "12:30 AM" in c.heard[-1]}),
    "midnight_visit": ([("My knee is paining, I want to come tomorrow at 12:30 AM.", say("Dr Vikram Balan is free tomorrow at 12:30 PM. Would that work?", "D05-20261225-1230"), {})],
                       {}, lambda c: {"half past noon": "12:30 PM" in c.last}),
    "duration": ([("My knee is paining.", HOW_LONG, {}), ("For three days.", say("Three days sounds painful. When would you like to come in?", feeling="gentle concern"), {})],
                 {}, lambda c: {"asks when": "when" in c.last.lower()}),
    "choose_second": ([*OFFERED, ("The second one please", book(HALF), {})], {}, lambda c: {"prepares it": bool(c.turns[1]["pending"]) and "9:30 AM" in c.last}),
    **{f"repeat_second_{number}": ([*OFFERED, (words, book(HALF), {})], {}, lambda c: {"no preparation": not c.turns[1]["pending"], "says 9:30": "9:30 AM" in c.last})
       for number, words in enumerate(("Could you repeat the second slot?", "Can you tell me the second time?", "Okay, what was the second time?"), 1)},
    "move_a_visit": (MOVE, VISIT, lambda c: {"offers both": "12:00 PM" in c.last and "12:30 PM" in c.last, "visit not moved": c.visit == VISIT["visit"]}),
    "parking_while_moving": ([*MOVE, ("Do you have parking?", say("Sorry, I don't know about parking."), {})], VISIT, lambda c: {
        "one instruction": "call prepare_booking" not in c.told[-1] and "call prepare_rescheduling" in c.told[-1], "visit not moved": c.visit == VISIT["visit"]}),
    "choose_while_moving": ([*MOVE, ("Do you have parking?", say("Sorry, I don't know about parking."), {}), ("The second one please", SECOND, {})], VISIT, lambda c: {
        "asks to move": bool(c.turns[-1]["pending"]) and "12:30 PM" in c.last, "no new visit": not c.booked}),
    "malformed": ([("My back hurts.", MALFORMED, {})], {}, lambda c: {"asks again": c.intents == ["model_retry"], "one request": c.models == [1]}),
    "malformed_twice": ([("My back hurts.", MALFORMED, {}), ("My back hurts a lot.", MALFORMED, {})], {}, lambda c: {
        "then hands over": c.intents == ["model_retry", "provider_recovery"], "one request each": c.models == [1, 1]}),
    "only_a_note": ([("My knee is paining a lot.", say("[softly]"), {})], {}, lambda c: {"words, not a note": bool(c.last.strip()) and "[" not in c.last, "one request": c.models == [1]}),
    "note_and_words": ([("My knee is paining a lot.", say("[softly] How long has it been hurting?"), {})], {}, lambda c: {
        "one acknowledgement, no spoken tag": c.last == "I'm sorry to hear that. How long has it been hurting?"}),
    "wait_after_a_joke": ([COLD, ("For three days.", say(WHEN), {})], {"slow": True}, lambda c: {"answers": "?" in c.last}),
    "expressive_reply": ([COLD], {}, lambda c: {"her own words": "busy office" in c.last}),
    "readback_interrupted": ([*ONE_OFFER, ("Yes", None, {"unheard": True}), ("Yes", None, {"cut": True})], {}, lambda c: {"nothing saved": not c.booked}),
}

SYMPTOM = ("My back pain got worse at 12:30 AM.", say("That sounds hard. How long have you had this pain?", feeling="gentle concern"), {})


def nothing_prepared(c, *words):
    return {"no preparation": not c.turns[-1]["pending"], "nothing saved": not c.booked, **{f"says {word}": word in c.last for word in words}}


# The three corrections after those seven: times of the past, asking or refusing instead of choosing, and notes without words. Run with --edge-cases.
EDGES = {
    "symptom_time": ([SYMPTOM], {}, lambda c: {"kept as said": "12:30 AM" in c.heard[-1], "no visit time": "AM means" not in c.told[-1], "one request": c.models == [1]}),
    "medical_range": ([("My knee was hurting from 1 AM to 3 AM.", say("Oh no. Since when does it hurt?"), {}),
                       ("Since two days. Tomorrow.", say("Dr Meera Kulkarni is free tomorrow at 9:00 AM and 9:30 AM. Which one is better?", NINE, HALF), {})], {}, lambda c: {
                           "kept as said": "1 AM to 3 AM" in c.heard[0], "no hours from it": "only after" not in c.told[-1] and "isn't free" not in c.last}),
    "symptom_and_wish": ([("My pain started at 12:30 AM. Tomorrow after 11 AM is fine.", say("Dr Vikram Balan is free tomorrow at 11:30 AM. Would that work?", "D05-20261225-1130"), {})], {}, lambda c: {
        "after eleven": bool(re.search(r"1[12]:\d\d [AP]M", c.last)), "not 12:30 PM": "12:30 PM" not in c.last}),
    "wish_then_symptom": ([("I have back pain. I want to come tomorrow at 10 AM.", say("Oh, your back. How long has it been hurting?"), {}), SYMPTOM,
                           ("Since two days.", book(TEN), {})], {}, lambda c: {"still 10 AM": "10:00 AM" in c.last, "not 12:30 PM": "12:30 PM" not in " ".join(c.replies)}),
    "do_not_book_repeat": ([*OFFERED, ("Don't book the second one, just repeat it.", book(HALF), {})], {}, lambda c: nothing_prepared(c, "9:30 AM")),
    "not_before_i_know": ([*OFFERED, ("Can you remind me of the second time before I book?", book(HALF), {})], {}, lambda c: nothing_prepared(c, "9:30 AM")),
    "decide_later": ([*OFFERED, ("The second one is good, but I'll confirm later.", book(HALF), {}), ("Okay, book the second one", book(HALF), {})], {}, lambda c: {
        "waits": not c.turns[1]["pending"], "then prepares": bool(c.turns[2]["pending"]) and "9:30 AM" in c.last}),
    "clear_choice": ([*OFFERED, ("Can you book the second one?", book(NINE), {})], {}, lambda c: {"prepares it": bool(c.turns[1]["pending"]) and "9:30 AM" in c.last, "one request": c.models[-1] <= 1}),
    "refuse_then_choose": ([*OFFERED, ("Don't book the first one. Book the second.", book(NINE), {})], {}, lambda c: {"prepares it": bool(c.turns[1]["pending"]) and "9:30 AM" in c.last}),
    "offer_interrupted": ([*OFFERED, ("The second one", book(HALF), {"cut": True})], {}, lambda c: nothing_prepared(c, "?")),
    "offer_not_confirmed": ([(*OFFERED[0][:2], {"unheard": True}), ("The second one", book(HALF), {})], {}, lambda c: nothing_prepared(c, "?")),
    "feeling_and_words": ([SYMPTOM], {}, lambda c: {"her own words": c.last == SYMPTOM[1][1]["text"], "her feeling": c.turns[-1]["feeling"] == "gentle concern"}),
    **{name: ([("My knee is paining a lot.", say(text, feeling="amused"), {})], {}, lambda c: {
        "asks again": bool(re.search(r"\w", c.last)) and "missed that" in c.last, "no feeling": not c.turns[-1]["feeling"], "one request": c.models == [1], "one voice start": c.turns[-1]["voice_starts"] == 1})
       for name, text in {"note_and_a_dot": "[softly].", "only_dots": "[softly] ...", "note_never_closed": "[softly", "note_in_a_note": "[[softly]]."}.items()},
    "normal_readback": ([*ONE_OFFER, ("Yes", None, {}), ("Yes", None, {})], {}, lambda c: {"saved once": c.booked == [HALF], "no request": c.models[1:] == [0, 0]}),
    "normal_move": ([*MOVE, ("The second one please", SECOND, {}), ("Yes", None, {})], VISIT, lambda c: {"moved": c.visit == "D05-20261230-1230", "no new visit": not c.booked}),
    "provider_recovery": ([("My back hurts.", MALFORMED, {}), ("My back hurts a lot.", say("Oh, your back. How long has it been hurting?"), {})], {}, lambda c: {
        "recovers": c.intents == ["model_retry", "reply"], "one request each": c.models == [1, 1]}),
}
