import pytest

from app.voice.interview import safe_interview_reply
from app.voice.interview_reply import CLARIFY_REQUEST, PROCESS_UNAVAILABLE, SCREENING_STAGE, InterviewReply


@pytest.mark.parametrize("chunks", [
    ["INTERVIEW\nWhat did you test?"],
    ["IN", "TER", "VIEW", "\r", "\nWhat did ", "you test?"],
    ["INTERVIEW", " What did ", "you test?"],
    ["INTERVIEW What did ", "you test?"],
    [" \n  INTERVIEW:", "What did you test?"],
])
def test_route_separator_and_stream_boundaries_keep_the_same_technical_answer(chunks):
    reply = InterviewReply("interview")
    assert ("".join(reply.feed(chunk) for chunk in chunks) + reply.flush()).strip() == "What did you test?"


@pytest.mark.parametrize("chunks", [
    ["INTERVIEWS\nUnexpected body."],
    ["INTERVIEWER Long unsupported marker followed by prose."],
    ["Unmarked content."],
    ["INTERVIEW"],
    ["INT", "ERVIEW-", "Unrecognized separator."],
])
def test_invalid_or_empty_reply_recovers_once(chunks):
    reply = InterviewReply("interview")
    assert "".join(reply.feed(chunk) for chunk in chunks) + reply.flush() == CLARIFY_REQUEST


@pytest.mark.parametrize(("scope", "prefix"), [("process", PROCESS_UNAVAILABLE), ("stage", SCREENING_STAGE)])
def test_application_only_routes_keep_same_line_model_body_silent(scope, prefix):
    reply = InterviewReply(scope)
    assert reply.feed("INTERVIEW I'll schedule your next round.") + reply.flush() == prefix


def test_same_line_mixed_response_keeps_the_recruitment_guard():
    reply = InterviewReply("mixed")
    technical = "How did you test the retry?"
    speech = reply.feed("MIXED How did you test the retry? I will pass my notes along to the recruitment team.")
    assert safe_interview_reply(speech) == f"{PROCESS_UNAVAILABLE} {technical}"
