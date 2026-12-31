"""Mira talks about the hospital and visits only, and doesn't end every reply with the same question."""

import pytest

from app.voice.mira_phone_identity import MORE_QUESTION, clean_reply
from app.voice.mira_topics import relevant
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, says

ONLY = "I can only help with hospital appointments."
OFFER = "Dr Meera Kulkarni is free on Wednesday at 11:30 AM. Would that suit you?"


def offer(text=OFFER, slot="D06-20261230-1130"):
    return "reply", {"text": text, "offered_slot_ids": [slot]}


def tell(text, **more):
    return "reply", {"text": text, **more}


def start(phone, *plans):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    return Talk(repo, docs, *plans)


JOKE, NEWS = tell("Here is one.", unrelated=True), tell("I don't follow that.", unrelated=True)


@pytest.mark.parametrize("words", [
    "Who is the prime minister of India?", "Who won the cricket match yesterday?", "What is the weather today?", "Tell me a joke",
    "Can you sing a song?", "What is 25 times 4?", "Write a python program", "What is the capital of France?", "Can you book a taxi for me?",
    "Book me a flight to Delhi", "What is the gold rate today?", "Will you marry me?", "I love you Mira", "Tell me today's news",
    "How to cook biryani?", "Which movie is good this week?", "Are you married?", "What's the IPL score?", "Order one pizza",
])
def test_the_model_may_refuse_questions_about_something_else(phone, words):  # noqa: F811
    assert says(start(phone, NEWS), words) == [f"{ONLY} What do you need help with?"]


@pytest.mark.parametrize("words", [
    "I got hurt playing cricket, can you help?", "My son fell in the football match, which doctor is good?", "Can I come after the match?",
    "Can you arrange a cab to the hospital?", "I have headache after watching movies, what to do?",
    "What is the time of the doctor?", "Good news, I am free on Monday",
    "What should I eat before the blood test?", "I read in the news about dengue, can I get a test?", "Is Dr Modi there?", "When it is raining my knee pain is more",
    "Book me an appointment", "I'm the president of my company and I have fever", "How old should my child be for paediatrics?", "Can I bring food for the patient?",
    "I feel like dying, what should I do?",
])
def test_real_needs_are_never_refused(words):
    assert relevant(clean_reply(words))


def test_an_unrelated_question_gets_one_polite_no_and_the_third_ends_the_call(phone):  # noqa: F811
    talk = start(phone, offer(), NEWS, JOKE, NEWS)
    first, *replies = says(talk, "I have knee pain, Wednesday morning", "Who won the cricket match?", "Tell me a joke", "Who is the prime minister?")
    assert first == f"I'm sorry to hear that. {OFFER}" and replies[0] == f"{ONLY} Would that suit you?"
    assert "?" not in replies[1] and replies[1] != replies[0]
    assert replies[2].endswith("Goodbye.") and talk.log[-1][2] == "phone_goodbye"
    assert not talk.booked()


def test_a_real_need_in_between_starts_the_count_again(phone):  # noqa: F811
    talk = start(phone, JOKE, NEWS, offer(), JOKE)
    says(talk, "Tell me a joke", "Who won the cricket match?", "I have knee pain", "Tell me a joke")
    assert talk.log[-1][2] == "off_topic"


def test_before_anything_is_offered_mira_asks_what_they_need(phone):  # noqa: F811
    assert says(start(phone, NEWS), "What is the weather today?") == [f"{ONLY} What do you need help with?"]


def test_the_offer_can_still_be_accepted_after_unrelated_questions(phone):  # noqa: F811
    talk = start(phone, offer(), NEWS, JOKE)
    replies = says(talk, "I have knee pain, Wednesday", "Who won the cricket match?", "Tell me a joke", "Okay", "Yes")
    assert "shall I book" in replies[3] and talk.booked() == ["D06-20261230-1130"]


def test_an_unrelated_question_at_the_final_question_saves_nothing_and_asks_again(phone):  # noqa: F811
    talk = start(phone, book("D06-20261230-1130"), NEWS)
    replies = says(talk, "Knee pain, Wednesday 11:30", "Who is the prime minister?")
    assert replies[1].startswith(ONLY) and "?" in replies[1] and not talk.booked()
    says(talk, "Yes")
    assert talk.booked() == ["D06-20261230-1130"]


def test_the_model_marks_other_unrelated_questions_and_its_answer_is_not_spoken(phone):  # noqa: F811
    talk = start(phone, tell("The Taj Mahal is in Agra.", unrelated=True), tell("Shah Jahan built it.", unrelated=True), tell("In 1653.", unrelated=True))
    replies = says(talk, "Where is the Taj Mahal?", "And who built it?", "In which year?")
    assert replies[0].startswith(ONLY) and not any(word in " ".join(replies) for word in ("Agra", "Jahan", "1653"))
    assert talk.log[-1][2] == "phone_goodbye"


def test_a_wrong_mark_does_not_refuse_a_health_need(phone):  # noqa: F811
    talk = start(phone, tell("Oh, that sounds painful. Since when do you have it?", unrelated=True))
    assert "only help" not in says(talk, "The match was great and I have knee pain")[0]


def test_an_emergency_always_wins(phone):  # noqa: F811
    talk = start(phone, JOKE, NEWS)
    says(talk, "Tell me a joke", "Who won the cricket match?", "My father has severe chest pain and can't breathe")
    assert talk.log[-1][2] == "phone_handoff" or "1 1 2" in talk.log[-1][1]


def test_a_side_question_is_answered_without_asking_about_the_time_again(phone):  # noqa: F811
    talk = start(phone, offer(), tell("I don't have the fees here, I'm afraid. Is 11:30 AM okay for you?"),
                 tell("She is an orthopaedics doctor. Does that work for you?"))
    replies = says(talk, "I have knee pain, Wednesday", "What is the fee?", "Is she a bone doctor?", "Okay", "Yes")
    assert replies[1] == "I don't have the fees here, I'm afraid." and replies[2] == "She is an orthopaedics doctor."
    assert "shall I book" in replies[3] and talk.booked() == ["D06-20261230-1130"]


def test_a_new_time_is_always_asked_about(phone):  # noqa: F811
    later = "Yes, 11:00 AM is also free. Would that be better?"
    talk = start(phone, offer(), offer(later, "D06-20261230-1100"))
    assert says(talk, "I have knee pain, Wednesday", "Is there anything a little early?")[1] == later


def test_anything_else_is_asked_once_for_each_booking(phone):  # noqa: F811
    talk = start(phone, book("D06-20261230-1130"), tell("Please come a little early."), tell("I don't have the fees here. Is there anything else I can help you with?"),
                 tell("Your visit is with Dr Meera Kulkarni on Wednesday at 11:30 AM."))
    replies = says(talk, "Knee pain, Wednesday 11:30", "Yes", "What time should I reach?", "What is the fee?", "Tell me about my appointment", "No, thank you")
    assert replies[1].endswith("Is there anything else I can help with?")
    assert not any("anything else" in reply for reply in replies[2:]), replies
    assert talk.log[-1][2] == "phone_goodbye"


@pytest.mark.parametrize("text", ["Is there anything else I can help with?", "Okay. Can I help you with anything else?", "Fine. Anything else?",
                                  "Sure. Do you need anything else today?"])
def test_ways_to_ask_for_more(text):
    assert MORE_QUESTION.search(text)
