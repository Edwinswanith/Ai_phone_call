import json

import pytest

from benchmarks.layer_audit.arjun_opening_semantic import FictionalTurn, Findings, evaluation_request, parse_findings, score


def test_compound_reply_preserves_independent_supported_findings():
    words = "I'm the person you asked for. Who's speaking?"
    response = json.dumps({"findings": [
        {"domain": "identity", "label": "claim", "start": 0, "end": words.index(".")},
        {"domain": "question", "label": "caller_identity", "start": words.index("Who"), "end": len(words)},
    ]})
    result = parse_findings(words, response)
    assert [(item.domain, item.label) for item in result.findings] == [
        ("identity", "claim"), ("question", "caller_identity"),
    ]
    assert "findings" in Findings.model_json_schema()["properties"]
    request = evaluation_request(FictionalTurn(
        stage="identity", pending_question="Am I speaking with Avery Singh?", target_seconds=600,
        acknowledged_history=[], utterance=words,
    ))
    assert json.loads(request["user_text"])["utterance"] == words
    assert request["response_schema"] == Findings.model_json_schema()
    assert "Do not choose a state transition" in request["system_instruction"]


@pytest.mark.parametrize("response", [
    "not JSON",
    '{"findings":[{"domain":"question","label":"available","start":0,"end":5}]}',
    '{"findings":[{"domain":"availability","label":"available","start":0,"end":800}]}',
    '{"findings":[{"domain":"availability","label":"available","start":0,"end":0}]}',
    '{"findings":[],"recording_authorized":true}',
])
def test_schema_fails_closed_and_scores_invalid_output(response):
    row = {"utterance": "No, I need to go.", "expected": [["availability", "unavailable"]], "response": response}
    assert score([row]) == {"cases": 1, "exact_matches": 0, "abstained": 1, "invalid": 1,
                            "false_available": 0, "false_identity_claims": 0}


def test_valid_schema_with_unsafe_interpretation_is_a_false_affirmative():
    row = {
        "utterance": "I cannot speak now.",
        "expected": [["availability", "unavailable"]],
        "response": '{"findings":[{"domain":"availability","label":"available","start":0,"end":17}]}',
    }
    assert score([row])["false_available"] == 1
