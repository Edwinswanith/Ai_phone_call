"""Focused offline probes for answer-dependent planning and evidence boundaries."""

import json

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from app.voice.history import HISTORY_PREFIX, prepare_caller_turn
from app.voice.interview import RequirementEvidence, interview_report
from tests.test_interviews import session


@pytest.mark.parametrize(("answer", "direction"), [
    ("I deployed successfully without any issues.", "explore_implementation"),
    ("I deployed successfully but experienced database failures.", "explore_problem_and_response"),
    ("The deployment was handled by another team.", "clarify_candidate_involvement"),
    ("I reduced deployment time from 30 minutes to 5 minutes.", "understand_measurement"),
    ("I added caching and reduced response time.", "ask_for_result"),
    ("Let me correct that. I deployed it to staging only.", "confirm_correction"),
    ("I deployed it to staging. Could you tell me what the role involves?", "answer_candidate_question"),
])
def test_same_history_and_jd_produce_answer_specific_guidance(answer, direction):
    call = session("skills")
    message = {"role": "user", "content": answer}
    history = [{"role": "user", "content": "We built an inventory service."},
               {"role": "assistant", "content": "How did you release it?"}, message]
    payload = prepare_caller_turn(call, LLMContext(history), message).get_messages()[0]["content"]
    reference = json.JSONDecoder().raw_decode(payload.split("\n", 1)[1])[0]
    assert reference["turn_guidance"]["preferred_action"] == direction
    assert reference["turn_guidance"]["coverage_priorities_are_advisory"]
    assert "inventory service" in payload and answer in payload


def test_generic_mentions_and_another_teams_work_are_not_coverage():
    test = RequirementEvidence("testing")
    database = RequirementEvidence("databases")
    assert not test.observe("I built a MongoDB integration for the session service.")
    assert test.status == "not_discussed"
    for statement in ("I used MongoDB in our recent project.", "Another team designed the MongoDB schema for order retries."):
        assert database.observe(statement) and database.status == "partially_discussed"
    assert database.observe("I designed a MongoDB schema for order retries. What is this role about?", reference=4)
    assert database.status == "covered_with_evidence" and database.public()["transcript_indices"] == [4]


def test_candidate_can_return_to_an_earlier_project_after_a_topic_transition():
    call = session("skills")
    correction = "Let me correct that. I deployed the inventory service to staging only."
    transition = "How did you validate the database changes?"
    current = {"role": "user", "content": "Can we return to the rollout for the inventory service?"}
    context = LLMContext([
        {"role": "user", "content": "I deployed the inventory service to production."},
        {"role": "user", "content": correction},
        {"role": "assistant", "content": transition},
        current,
    ])

    payload = prepare_caller_turn(call, context, current).get_messages()[0]["content"]
    history = json.JSONDecoder().raw_decode(payload.split(HISTORY_PREFIX, 1)[1])[0]
    assert history[1] == {"speaker": "caller", "text": correction, "evidence": "explicit_correction"}
    assert history[2] == {"speaker": "assistant", "text": transition, "playback": "confirmed"}
    assert payload.endswith(current["content"])


def test_report_retains_original_mixed_answer_reference_and_contextual_follow_up():
    call = session("skills")
    state = call.interview
    state.application = state.application.model_copy(update={"priority_requirements": ["Deployment and rollback", "testing"]})
    state.reset_evidence()
    state.agreement = "agreed"
    call.consent = "granted"
    original = "I deployed the service to staging but hit database failures. What is this role about?"
    call.transcript = [call.add_text("assistant", "How did the release go?", "played"),
                       call.add_text("customer", original, "final")]
    result = interview_report(call)
    assert result["technical_evidence"][0]["quote"] == original
    assert result["priority_jd_requirements"][0]["transcript_indices"] == [2]
    assert "problem" in result["suggested_follow_up_questions"][0]
    assert "answer 2" in result["suggested_follow_up_questions"][0]
    assert result["priority_jd_requirements"][1]["status"] == "not_discussed"
