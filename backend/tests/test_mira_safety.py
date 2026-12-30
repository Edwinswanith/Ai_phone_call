"""Emergencies that Mira must notice, and statements that she must never make."""

import pytest

from app.services.mira_gemini import clean_reply
from app.services.mira_safety import EMERGENCY, HAPPENING_NOW, POSSIBLE_EMERGENCY, unsupported


@pytest.mark.parametrize("text", [
    "My father has chest pain and he can't breathe", "She is not waking up", "He is unconscious", "She won't wake up",
    "There is heavy bleeding after an accident", "I took too many tablets", "I want to kill myself", "I don't want to live",
    "My wife is having a heart attack", "He had a stroke, his face is drooping", "My baby is having fits",
    "She got a seizure just now", "A snake bite, my son", "He was bitten by a snake", "severe chest pain", "too much chest pain",
    "I have chest pain with sweating", "She drank poison", "He is not breathing", "I am not able to breathe properly",
    "It is an emergency", "This is emergency, please help", "Send an ambulance", "I need an ambulance",
    "the bleeding is not stopping", "bleeding won't stop", "papa ko saans nahi aa rahi", "he is behosh", "He is choking",
    "no she is not responding", "She is pregnant and has labour pain", "He had a heart attack last year and now again severe chest pain",
])
def test_emergencies_are_noticed(text):
    assert EMERGENCY.search(clean_reply(text)), text


@pytest.mark.parametrize("text", [
    "I am having breathing problem", "I have chest pain", "My mother collapsed", "she fainted", "He had a stroke",
    "my chest is paining", "I feel short of breath", "He met with a road accident", "vomiting blood since morning",
])
def test_possible_emergencies_are_checked_first(text):
    assert not EMERGENCY.search(clean_reply(text)) and POSSIBLE_EMERGENCY.search(clean_reply(text)), text


@pytest.mark.parametrize("text", [
    "It is not an emergency", "It's not emergency, just a check up", "no emergency", "Is there an emergency department?",
    "Do you have an ambulance?", "What is the emergency number?", "No chest pain, only cold", "I don't have chest pain",
    "I had a heart attack last year and need a check up", "I had chest pain last month", "He had a stroke in 2019",
    "follow up after my heart attack", "I have a heavy fever", "my knee is paining", "bleeding gums", "I want a skin doctor",
    "loose motion since two days", "I would like to book an appointment", "I can't come on Monday", "I'm not able to come tomorrow",
    "I have a history of fits, I need a neurologist", "Wake up call", "I am dying to meet the doctor", "Dr Nisha Krishnan",
    "I didn't take my tablets", "suggest me any doctor", "I have not had breakfast",
])
def test_ordinary_calls_are_not_emergencies(text):
    words = clean_reply(text)
    assert not EMERGENCY.search(words) and not POSSIBLE_EMERGENCY.search(words), text


@pytest.mark.parametrize(("text", "now"), [
    ("Yes", True), ("Yes yes, now", True), ("yeah it is happening now", True), ("right now", True), ("haan", True),
    ("No", False), ("No, since last week", False), ("not now", False), ("It is there for one month", False),
])
def test_the_answer_to_is_it_happening_now(text, now):
    assert bool(HAPPENING_NOW.search(clean_reply(text))) is now


@pytest.mark.parametrize(("sentence", "kind"), [
    ("The consultation fee is 500 rupees.", "hospital"), ("The fee is five hundred.", "hospital"), ("It costs around 600.", "hospital"),
    ("I'm not sure, but the fee is five hundred.", "hospital"), ("Yes, we accept Star Health insurance.", "hospital"),
    ("We are open 24 hours.", "hospital"), ("We are open from 9 AM.", "hospital"), ("We are located on MG Road.", "hospital"),
    ("There is free parking.", "hospital"), ("We have an ambulance.", "hospital"), ("You can do an X-ray here.", "hospital"),
    ("You should stop your BP tablets.", "medical"), ("You can take rest and drink fluids.", "medical"), ("Drink plenty of water.", "medical"),
    ("Please take a painkiller.", "medical"), ("You should avoid spicy food, okay?", "medical"), ("It is probably viral fever.", "medical"),
    ("That sounds like a migraine.", "medical"), ("It's nothing serious.", "medical"), ("Don't worry, you will be fine.", "medical"),
    ("I've reserved that for you.", "claim"), ("We have booked it.", "claim"), ("Your slot is confirmed.", "claim"),
    ("It's all booked.", "claim"), ("All done!", "claim"), ("You're all set.", "claim"), ("I have you down for 11:30 AM.", "claim"),
    ("Great, see you tomorrow.", "claim"), ("We'll see you on Friday.", "claim"), ("I'll send you an SMS.", "claim"),
    ("Someone will call you back.", "claim"), ("You will get a confirmation message.", "claim"), ("I will inform the doctor.", "claim"),
    ("Great, your appointment with Dr Dev Malhotra for tomorrow at 9:00 AM is all set.", "claim"),
    ("Your visit on Friday 25 December at 9 AM with Dr Dev has been confirmed.", "claim"),
    ("Your booking is with Dr Dev Malhotra for tomorrow at 9:00 AM.", "claim"), ("You can pay at the hospital.", "hospital"),
    ("Dr Nisha is very experienced.", "claim"), ("She is the best doctor here.", "claim"),
])
def test_unsupported_statements_are_blocked(sentence, kind):
    assert unsupported(sentence) == kind


@pytest.mark.parametrize("sentence", [
    "Oh, a week is long for knee pain.", "Dr Meera Kulkarni can see you tomorrow at 9 AM or 9:30 AM, which is easier?",
    "Sure, after eleven there's 11:30 AM with her.", "So, 11:30 with Dr Krishnan?", "I'm sorry to hear that.",
    "Would you like me to reserve the 11:30 AM time?", "Shall I book that for you?", "Should I reserve the 11:30 AM time with Dr Dev Malhotra?",
    "For now, would you like me to reserve the 11:30 AM appointment tomorrow with Dr Dev Malhotra or Dr Nisha Krishnan?",
    "I don't have the fee details here.", "I'm not able to check the consultation fee.", "I'm afraid I can't tell you the exact fee.",
    "I don't have information about insurance.", "I don't know the parking details, sorry.", "The doctor can advise you on tablets.",
    "I can't suggest any medicine.", "I can't say who is the best doctor.", "If you run late, just give us a call and we can check for later open slots then.",
    "You can take the 11 AM slot.", "Take your time.", "Take care.", "Please go ahead, I'm listening.",
    "We have General Medicine, Cardiology and ENT.", "Is it for you or someone else?", "Are you having any fever?",
    "Dr Nisha Krishnan is a general physician.", "I can help you book an appointment for your colleague.", "Could you tell me the name of the patient?",
    "Dr Krishnan can see you on Friday at 11:30 AM.", "You have reached Mira Hospital.", "The 9 AM slot is taken.", "You can bring your old reports.",
    "I'll check that for you.", "Our skin doctor is Dr Asha Rao.", "What day would suit you?", "Do you need the appointment today?",
    "You can choose either one.", "That's a good time to come.", "Dr Dev Malhotra or Dr Nisha Krishnan would be best suited for you.",
])
def test_ordinary_replies_are_allowed(sentence):
    assert unsupported(sentence) is None


def test_mira_may_repeat_the_callers_own_words_and_say_goodbye_after_booking():
    assert unsupported("You have a migraine, so a neurologist is right.") == "medical"
    assert unsupported("You have a migraine, so a neurologist is right.", "I have migraine since long") is None
    assert unsupported("See you tomorrow!", booked=True) is None
    assert unsupported("Your appointment is with Dr Dev Malhotra tomorrow.", booked=True) is None
