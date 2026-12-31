"""What the patient hears when the model acknowledges a concern, skips it or repeats itself."""

import pytest

from app.services.mira_safety import HEADACHE_CHECK
from test_mira_natural_conversation import find, says, talk, tell
from test_mira_phone import phone  # noqa: F401
from test_mira_prompt_regressions import feels


def test_bare_first_question_then_duration_only(phone):  # noqa: F811
    question = "How long have you had the headache?"
    next_step = "Dr Dev Malhotra in General Medicine can see you. When would you like to come?"
    call = talk(phone, feels(question, "gentle concern"), tell("I'm sorry to hear that. " + next_step))
    assert says(call, "I have a headache.") == ["I'm sorry to hear that. " + question]
    assert call.engine.feeling == "gentle concern"
    assert says(call, "Since yesterday.") == [next_step]
    assert call.engine.feeling == "" and call.engine.generate.await_count == 2
    heard = [part.function_response.response["spoken"] for turn in call.engine.state.history
             for message in turn for part in message.parts if part.function_response]
    assert heard == [entry[1] for entry in call.log]


def test_a_specific_acknowledgement_survives_a_doctor_correction(phone):  # noqa: F811
    words = "That sounds uncomfortable. Dr Aditi Narang in Neurology is free tomorrow at 9:00 AM. Would that work?"
    call = talk(phone, ("reply", {"text": words, "feeling": "warm", "offered_slot_ids": ["D07-20261225-0900"]}))
    answer = says(call, "I've had a headache since this morning.")[0]
    assert answer.startswith("That sounds uncomfortable. Dr Dev Malhotra") and "General Medicine" in answer
    assert "sorry" not in answer.lower() and answer.count("?") == 1
    assert call.engine.feeling == "warm" and call.engine.sympathised


def test_the_caller_is_worried_about_their_child(phone):  # noqa: F811
    words = "I can see why you're worried. How long has she had the fever?"
    call = talk(phone, feels(words, "warm and steady"))
    assert says(call, "My daughter has a fever and I'm worried.") == [words]
    assert call.engine.feeling == "warm and steady"


def test_keep_one_acknowledgement_then_listen_for_a_new_concern(phone):  # noqa: F811
    call = talk(phone, tell("I'm sorry to hear that. That sounds tiring. How long have you had the cough?"),
                tell("That sounds uncomfortable. When would you like to come?"))
    assert says(call, "My cough keeps me up at night.", "Since Monday. My ear also hurts.") == [
        "That sounds tiring. How long have you had the cough?",
        "That sounds uncomfortable. When would you like to come?"]


@pytest.mark.parametrize("words", ["I'd like a routine check-up.", "I don't have a headache. Just a follow-up.",
                                   "I had a headache last year. I'm fine now.", "Do you see patients with headaches?", "Do you have a headache specialist?"])
def test_scheduling_alone_does_not_need_sympathy(phone, words):  # noqa: F811
    question = "When would you like to come in?"
    assert says(talk(phone, tell(question)), words) == [question]


def test_no_double_apology_if_the_day_is_full(phone):  # noqa: F811
    call = talk(phone, find("2027-11-10", department="general-medicine", caller_is_unwell=True))
    answer = says(call, "I have a fever and want an appointment on 10 November 2027.")[0]
    assert answer.startswith("I'm sorry you're feeling unwell. Nobody in General Medicine")
    assert answer.lower().count("sorry") == 1 and answer.count("?") == 1


def test_offering_a_nearby_time_keeps_the_acknowledgement(phone):  # noqa: F811
    call = talk(phone, find("2026-12-25", department="general-medicine", caller_is_unwell=True))
    answer = says(call, "I have a fever since last night and I need tomorrow at 8 AM.")[0]
    assert answer.startswith("I'm sorry you're feeling unwell. 8:00 AM isn't free.") and "9:00 AM" in answer
    assert not call.booked()


def test_emergency_check_still_comes_first(phone):  # noqa: F811
    call = talk(phone)
    assert says(call, "I have a very severe headache.") == [HEADACHE_CHECK]
    assert call.engine.generate.await_count == 0


def test_repeated_apology_for_new_symptom_is_rephrased(phone):  # noqa: F811
    call = talk(phone, tell("I'm sorry to hear that. How long have you had the headache?"),
                tell("I’m sorry to hear that. When would you like to come in?"))
    answers = says(call, "I have a headache.", "Since yesterday. My ear hurts too.")
    assert answers[1] == "That sounds uncomfortable. When would you like to come in?"


def test_caller_adds_worry_instead_of_just_duration(phone):  # noqa: F811
    call = talk(phone, tell("That sounds uncomfortable. How long have you had the cough?"),
                tell("When would you like to come in?"))
    assert says(call, "I have a cough.", "Since Monday, and I'm really worried.")[1] == (
        "I can see why you're worried. When would you like to come in?")


@pytest.mark.parametrize("request_words", ["I have no knee pain, just a routine check-up.", "I only want my annual check-up.",
                                           "I had a headache last year. I'm fine now."])
def test_drop_an_unnecessary_generic_apology_for_a_routine_visit(phone, request_words):  # noqa: F811
    call = talk(phone, feels("I'm sorry to hear that. When would you like to come in?", "sad"))
    assert says(call, request_words) == ["When would you like to come in?"]
    assert not call.engine.feeling


@pytest.mark.parametrize("words", ["I'm not feeling well.", "I have a headache, it hasn't gone away.",
                                   "My headache is gone, but I have ear pain.", "No fever, but my ear hurts."])
def test_a_negative_word_does_not_dismiss_current_discomfort(phone, words):  # noqa: F811
    question = "Are you experiencing any other discomfort?"
    answer = says(talk(phone, tell(question)), words)[0]
    assert answer == "I'm sorry to hear that. " + question


@pytest.mark.parametrize("note", ["laughing", "very sad", "sobbing", "playful"])
def test_an_inappropriate_performance_note_does_not_reach_the_voice(phone, note):  # noqa: F811
    words = "I'm sorry to hear that. How long have you had the headache?"
    call = talk(phone, feels(words, note))
    assert says(call, "I have a headache.") == [words]
    assert call.engine.feeling == "gentle concern"


# ------------------------------------------------------------ Found while the change was fitted into this version

SORRY = "I'm sorry to hear that. "
QUESTION = "How long has it been hurting?"
WHEN = "When would you like to come in?"


@pytest.mark.parametrize("words", ["My father passed away last month.", "Last time I waited two hours and nobody helped me."])
def test_kind_words_for_something_else_are_never_removed(phone, words):  # noqa: F811
    call = talk(phone, tell(SORRY + QUESTION), tell(SORRY + WHEN))
    assert says(call, "My knee is paining.", words)[1] == SORRY + WHEN


@pytest.mark.parametrize("kind", ["Knee pain makes moving around very hard.", "Knee pain can be so uncomfortable.", "That must be exhausting."])
@pytest.mark.parametrize("answer", ["Two weeks", "Since Monday", "Yes, knee pain", "Tomorrow after 5"])
def test_her_own_kind_words_count_so_no_apology_follows(phone, kind, answer):  # noqa: F811
    call = talk(phone, tell(f"{kind} {QUESTION}"), feels(SORRY + WHEN, "gentle"))
    replies = says(call, "My knee is paining.", answer)
    assert replies == [f"{kind} {QUESTION}", WHEN] and call.engine.feeling == "gentle"  # The model's feeling stays.


@pytest.mark.parametrize("words", ["I'm worried I will be late, I want an appointment.", "My headache went away, I just need an appointment.",
                                   "Is there any doctor for knee pain?", "Which doctor treats back pain?", "She doesn't have fever, only a check-up."])
def test_no_feelings_or_problems_are_assumed(phone, words):  # noqa: F811
    assert says(talk(phone, tell(WHEN)), words) == [WHEN]


@pytest.mark.parametrize("words", ["No my knee is paining", "I get no relief from my back pain", "I've had headaches since last year", "Do you have time for my knee pain?",
                                   "My stomach hurts", "I have fever, cough and body pain", "My grandmother has body pain"])
def test_a_current_problem_is_acknowledged_once(phone, words):  # noqa: F811
    assert says(talk(phone, tell("Since when?")), words) == [SORRY + "Since when?"]


def test_a_pile_of_sympathy_becomes_one_sentence(phone):  # noqa: F811
    call = talk(phone, feels(f"Oh no, I'm so sorry to hear that. That sounds really painful. You poor thing. {QUESTION}", "sobbing"))
    assert says(call, "My knee is paining.") == [f"That sounds really painful. {QUESTION}"] and call.engine.feeling == "gentle concern"


@pytest.mark.parametrize("note", ["giggling", "weeping", "tearful", "heartbroken", "chuckling softly", "dramatic sigh"])
def test_no_theatre_beside_her_own_kind_words(phone, note):  # noqa: F811
    call = talk(phone, feels(f"Knee pain makes walking hard. {QUESTION}", note))
    assert says(call, "My knee is paining.") and call.engine.feeling == "gentle concern"


@pytest.mark.parametrize("note", ["warm and steady", "soft and caring", "patient and attentive", "calm, reassuring"])
def test_the_models_own_feeling_is_free_and_belongs_to_one_reply(phone, note):  # noqa: F811
    call = talk(phone, feels(QUESTION, note), tell(WHEN))
    says(call, "My knee is paining.")
    assert call.engine.feeling == note
    says(call, "Two weeks")
    assert call.engine.feeling == ""


def test_the_callers_own_joke_may_still_be_light(phone):  # noqa: F811
    call = talk(phone, feels("Everyone's keeping their distance! How long have you had it?", "amused"))
    assert says(call, "This cold is so bad, my whole office is avoiding me!") == ["Everyone's keeping their distance! How long have you had it?"]
    assert call.engine.feeling == "amused"


def test_an_emergency_later_in_the_call_has_no_sympathy_in_front(phone):  # noqa: F811
    call = talk(phone, feels(QUESTION, "gentle concern"))
    answer = says(call, "My knee is paining.", "Now my chest is paining and I can't breathe")[1]
    assert answer.startswith("If this may be a medical emergency, please call 1 1 2") and call.log[-1][2] == "phone_emergency"
    assert call.engine.generate.await_count == 1  # Its calm voice: test_an_emergency_is_calm_even_after_an_amused_reply.


def test_a_time_that_is_taken_gets_no_second_sorry(phone):  # noqa: F811
    call = talk(phone, tell(QUESTION), tell(SORRY + "10:00 AM isn't free. " + WHEN))
    assert says(call, "My knee is paining.", "Tomorrow at 10")[1].lower().count("sorry") <= 1
