from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.phone import mask_number, normalize_indian_mobile
from tests.conftest import ALLOWED, make_settings, plivo_accepted, post_call

PATH = "/api/authorized-recipients"
TOKEN = "synthetic-operator-token-for-recipient-tests"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
DASHBOARD = {"Origin": "http://localhost:5173", "X-AiraLexo-Request": "dashboard"}
SECOND = "+917654321098"
THIRD = "+916543210987"


def add(client, number=SECOND, *, consent=True, headers=AUTH):
    return client.post(PATH, headers=headers, json={"number": number, "consent_confirmed": consent})


@pytest.mark.parametrize("raw", ["7654321098", "+91 76543 21098", "91(76543)-21098", "0091 7654321098", "07654321098"])
def test_normalize_supported_formats(raw):
    assert normalize_indian_mobile(raw) == SECOND


@pytest.mark.parametrize("raw", ["+14155552671", "+912212345678", "+91765432109", "7654321098 x1", "７６５４３２１０９８", ""])
def test_reject_invalid_indian_mobile(raw):
    assert normalize_indian_mobile(raw) is None


def test_management_needs_a_session_and_origin_for_cookie_mutations(tmp_path):
    settings = make_settings(conversation_operator_token=TOKEN, conversation_session_db=tmp_path / "sessions.sqlite3")
    browser = TestClient(create_app(settings=settings), base_url="https://localhost")
    assert browser.get(PATH).status_code == 401
    assert add(browser, headers={}).status_code == 401
    assert browser.delete(f"{PATH}/00000000-0000-0000-0000-000000000000").status_code == 401

    assert browser.post("/api/operator/session", headers=AUTH | DASHBOARD).status_code == 200
    roster = browser.get(PATH)
    assert roster.headers["Cache-Control"] == "private, no-store"
    assert [(entry["number"], entry["confirmed_at"]) for entry in roster.json()] == [(ALLOWED, None)]
    assert browser.get(PATH, headers={"Origin": "https://example.org"}).status_code == 403
    assert add(browser, headers={}).status_code == 403
    assert add(browser, headers={"Origin": DASHBOARD["Origin"]}).status_code == 403
    assert add(browser, headers=DASHBOARD | {"Origin": "https://example.org"}).status_code == 403
    response = add(browser, headers=DASHBOARD)
    assert response.status_code == 201
    url = f"{PATH}/{response.json()['id']}"
    assert browser.delete(url).status_code == 403
    assert browser.delete(url, headers=DASHBOARD).status_code == 204


def test_confirmation_validation_duplicates_and_private_numbers(client_factory):
    client = client_factory(conversation_operator_token=TOKEN)
    assert add(client, consent=False).status_code == 422
    assert add(client, consent="true").status_code == 422
    assert client.post(PATH, json={"number": SECOND}, headers=AUTH).status_code == 422
    assert add(client, "+14155552671").status_code == 422
    created = add(client, "076543 21098")
    assert created.status_code == 201
    assert created.json()["number"] == SECOND
    assert datetime.fromisoformat(created.json()["confirmed_at"]).utcoffset().total_seconds() == 0
    assert add(client, "+91 76543-21098").status_code == 409
    status = client.get("/api/providers/status")
    assert status.json()["calling"]["allowlist"] == sorted([mask_number(ALLOWED), mask_number(SECOND)])
    assert SECOND not in status.text and ALLOWED not in status.text


def test_persistence_and_empty_registry_do_not_reimport(client_factory):
    original = client_factory(conversation_operator_token=TOKEN)
    new_recipient = add(original).json()
    restarted = client_factory(conversation_operator_token=TOKEN, test_call_allowlist=THIRD)
    recipients = restarted.get(PATH, headers=AUTH).json()
    assert {entry["number"] for entry in recipients} == {ALLOWED, SECOND}
    assert new_recipient in recipients
    for entry in recipients:
        assert restarted.delete(f"{PATH}/{entry['id']}", headers=AUTH).status_code == 204
    again = client_factory(conversation_operator_token=TOKEN)
    assert again.get(PATH, headers=AUTH).json() == []
    assert post_call(again, ALLOWED).status_code == 403


def test_basic_calls_enforce_removal_optout_and_unchanged_limits(client_factory, provider):
    provider.handler = plivo_accepted
    client = client_factory(conversation_operator_token=TOKEN, call_rate_limit_max=2)
    second = add(client).json()
    third = add(client, THIRD).json()
    assert post_call(client, "+919876000000").status_code == 403
    assert post_call(client, ALLOWED).status_code == 200
    assert post_call(client, SECOND).status_code == 200
    assert post_call(client, SECOND).status_code == 409
    assert post_call(client, THIRD).status_code == 429

    client.app.state.conversations.store.opt_out(SECOND)
    assert next(entry for entry in client.get(PATH, headers=AUTH).json() if entry["id"] == second["id"])["opted_out"]
    assert post_call(client, SECOND).json()["error"]["code"] == "recipient_opted_out"
    assert client.delete(f"{PATH}/{second['id']}", headers=AUTH).status_code == 204
    assert add(client).status_code == 409
    assert client.delete(f"{PATH}/{third['id']}", headers=AUTH).status_code == 204
    assert post_call(client, THIRD).json()["error"]["code"] == "recipient_not_allowlisted"
    assert [provider.json_body(index)["to"] for index in range(len(provider.call_requests()))] == [ALLOWED, SECOND]


def test_documented_recording_consent_is_separate_private_and_persistent(client_factory):
    client = client_factory(conversation_operator_token=TOKEN)
    recipient = add(client).json()
    assert recipient["prior_recording_consent_at"] is None
    url = f"{PATH}/{recipient['id']}/recording-consent"
    body = {"reference": "Consent form A123", "recording_consent_confirmed": True}
    assert client.post(url, json=body).status_code == 401
    assert client.post(url, json=body | {"recording_consent_confirmed": False}, headers=AUTH).status_code == 422
    assert client.post(url, json=body | {"reference": "  "}, headers=AUTH).status_code == 422
    result = client.post(url, json=body, headers=AUTH)
    assert result.status_code == 200
    assert result.json()["prior_recording_consent_at"]
    assert result.json()["prior_recording_consent_reference"] == body["reference"]
    assert body["reference"] not in client.get("/api/providers/status").text
    restarted = client_factory(conversation_operator_token=TOKEN)
    assert restarted.app.state.authorized_recipients.prior_recording_consent(SECOND) == result.json()["prior_recording_consent_at"]
    assert restarted.delete(url, headers=AUTH).status_code == 204
    assert restarted.app.state.authorized_recipients.prior_recording_consent(SECOND) is None
    assert restarted.app.state.authorized_recipients.contains(SECOND)


def test_upgrade_existing_registry_preserves_recipients_without_recording_consent(tmp_path):
    import sqlite3
    from contextlib import closing

    from app.services.authorized_recipients import AuthorizedRecipients

    database = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE recipients (id TEXT PRIMARY KEY NOT NULL, number TEXT UNIQUE NOT NULL, confirmed_at TEXT)")
        db.execute("INSERT INTO recipients VALUES ('legacy', ?, NULL)", (ALLOWED,))
        db.execute("PRAGMA user_version = 1")
    registry = AuthorizedRecipients(database, {SECOND})
    assert [(row.number, row.prior_recording_consent_at) for row in registry.list()] == [(ALLOWED, None)]
