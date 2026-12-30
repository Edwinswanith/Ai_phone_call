"""Patients also call from abroad. Their number comes with or without the plus."""

import pytest

from app.api.mira_phone import _number
from app.voice.mira_phone_identity import PhoneGemini
from test_mira_phone import CALL_ID, CALLBACK, FIELDS, phone, signed  # noqa: F401
from test_mira_whole_calls import book, fill, says, Talk
import test_mira_whole_calls as calls

UK = "+447700900123"


@pytest.mark.parametrize("sent, kept", [("447700900123", UK), (UK, UK), ("00447700900123", UK), ("12025550123", "+12025550123"), ("919876543210", "+919876543210"),
                                        ("9876543210", "+919876543210"), ("", ""), ("anonymous", ""), ("123", ""), ("07700900123", "")])
def test_numbers_from_abroad_are_kept(sent, kept):
    assert _number(sent) == kept


def test_a_call_from_the_uk_is_answered(phone):  # noqa: F811
    client, _, docs, _ = phone
    fields = FIELDS | {"From": "447700900123"}
    assert "<Stream" in client.post(CALLBACK + "/answer", data=fields, headers=signed(CALLBACK + "/answer", fields)).text
    assert docs.rows_by_name["sessions"][0]["caller_number"] == UK


def test_a_caller_from_the_uk_books_and_is_known_next_time(phone, monkeypatch):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)
    monkeypatch.setattr(calls, "CALLER", UK)
    says(Talk(repo, docs, book("D06-20261230-1100")), "Knee pain, Wednesday 11 with Dr Meera", "Anita Rao", "Yes")
    assert [row["phone_number"] for row in docs.rows_by_name["appointments"]] == [UK]
    repo.finish(CALL_ID)
    engine = PhoneGemini(repo, repo.reserve("second", UK, 180)[0])
    engine.recognise()
    assert engine.known == "Anita Rao"
